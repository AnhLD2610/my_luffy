# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import itertools
from typing import Iterable, Tuple

import torch
import numpy as np
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import masked_mean
from verl.utils.seqlen_balancing import rearrange_micro_batches
import verl.utils.torch_functional as verl_F

__all__ = ['MIXDataParallelPPOActor']

from verl.workers.actor.dp_actor import DataParallelPPOActor

class MIXDataParallelPPOActor(DataParallelPPOActor):
    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
    ):
        super().__init__(config, actor_module, actor_optimizer)
        self.use_adaptive_temperature = self.config.use_adaptive_temperature
        self.adaptive_temperature_target_entropy = self.config.adaptive_temperature_target_entropy
        if self.use_adaptive_temperature:
            self.log_alpha = torch.tensor(np.log(self.config.entropy_coeff), dtype=torch.float)
            self.log_alpha.requires_grad = True
            from torch import optim
            self.alpha_optimizer = optim.AdamW([self.log_alpha],
                                          lr=self.config.alpha_lr,
                                          betas=(0.9, 0.999),
                                          weight_decay=1e-2)
        else:
            self.alpha_optimizer = None
            
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size == 0
        self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        temperature = data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids', 'old_log_probs', 'advantages', 'prefix_mask']
        if self.config.use_kl_loss:
            select_keys.append('ref_log_prob')
        if self.config.use_off_policy_loss and self.config.off_policy_loss_impl == 'seq':
            select_keys.append('on_logprobs_mean')
            select_keys.append('on_logprobs_std')
        if self.config.use_off_policy_loss and self.config.use_off_policy_probs:
            select_keys.append('target_probs')
        # start_modify
        if self.config.use_ntp_loss:
            select_keys.append('all_wrong_mask')
            select_keys.append('tgt_input_ids')
        # end_modify

        batch = data.select(batch_keys=select_keys).batch

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for _ in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size)

                self.actor_optimizer.zero_grad()
                if self.alpha_optimizer is not None:
                    self.alpha_optimizer.zero_grad()

                for data in micro_batches:
                    print("MICROBATCH STEP")
                    data = data.cuda()  # actor device is cpu when using offload
                    responses = data['responses']
                    response_length = responses.size(1)
                    attention_mask = data['attention_mask']
                    response_mask = attention_mask[:, -response_length:]
                    old_log_prob = data['old_log_probs']
                    advantages = data['advantages']

                    clip_ratio = self.config.clip_ratio
                    entropy_coeff = self.config.entropy_coeff

                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature)

                    if self.config.use_sft_multitask_loss:
                        assert self.config.use_off_policy_loss is False, 'Either use off-policy loss or sft multitask loss. You cannot set both to be True.'
                        from .mix_core_alg import compute_sft_pure_loss
                        off_policy_mask = data['prefix_mask'].any(-1) # [No]
                        off_policy_logprob = log_prob[off_policy_mask]
                        off_policy_eos_mask = response_mask[off_policy_mask]
                        
                        sft_loss = compute_sft_pure_loss(log_prob=off_policy_logprob,
                                                        eos_mask=off_policy_eos_mask)
                        if off_policy_logprob.numel() == 0:
                            sft_loss = torch.tensor(0.0)
                        
                        on_policy_mask = ~off_policy_mask
                        on_policy_logprob = log_prob[on_policy_mask]
                        on_policy_old_logprob = old_log_prob[on_policy_mask]
                        
                        # assert self.config.algorithm.adv_estimator == 'grpo_split'
                        # The on-policy advantages should not be computed together with the off-policy rewards
                        on_policy_advantages = advantages[on_policy_mask]
                        on_policy_eos_mask = response_mask[on_policy_mask]
                        
                        pg_loss, pg_clipfrac, ppo_kl = core_algos.compute_policy_loss(
                            old_log_prob=on_policy_old_logprob, log_prob=on_policy_logprob,
                            advantages=on_policy_advantages,
                            eos_mask=on_policy_eos_mask,
                            cliprange=clip_ratio,
                            loss_remove_token_mean=self.config.loss_remove_token_mean,
                            loss_remove_clip=self.config.loss_remove_clip
                        )
                        
                        pg_loss = sft_loss * self.config.sft_loss_coef + pg_loss

                    elif self.config.use_off_policy_loss:
                        from .mix_core_alg import compute_token_on_off_policy_loss
                        loss_fn = compute_token_on_off_policy_loss

                        ret_dict = loss_fn(old_log_prob=old_log_prob, 
                            log_prob=log_prob,
                            advantages=advantages,
                            eos_mask=response_mask,
                            cliprange=clip_ratio,
                            clip_upper_bound=self.config.clip_upper_bound,
                            prefix_mask=data['prefix_mask'],
                            off_cliprange=self.config.off_policy_cliprange,
                            off_normalize=self.config.off_policy_normalize,
                            off_max_clip=self.config.off_policy_max_clip if self.config.off_policy_max_clip != -1 else None,
                            off_min_clip=self.config.off_policy_min_clip if self.config.off_policy_min_clip != -1 else None,
                            all_max_clip=self.config.all_max_clip if self.config.all_max_clip != -1 else None,
                            off_policy_reshape=self.config.off_policy_reshape,
                            off_policy_reshape_weight=self.config.off_policy_reshape_weight,
                            off_policy_reshape_pow_exp=self.config.off_policy_reshape_pow_exp,
                            on_policy_reshape=self.config.on_policy_reshape,
                            on_policy_reshape_weight=self.config.on_policy_reshape_weight,
                            on_policy_reshape_pow_exp=self.config.on_policy_reshape_pow_exp,
                            target_probs=data['target_probs'] if 'target_probs' in data else None,
                            loss_remove_token_mean=self.config.loss_remove_token_mean,
                            loss_remove_clip=self.config.loss_remove_clip
                        )
                        pg_loss = ret_dict['pg_loss']
                        off_pg_loss = ret_dict['off_pg_loss']
                        on_pg_loss = ret_dict['on_pg_loss']
                        off_pg_clipfrac = ret_dict['off_pg_clipfrac']
                        pg_clipfrac = ret_dict['on_pg_clipfrac']
                        ppo_kl = ret_dict['ppo_kl']
                        
                        data = {
                            'actor/off_pg_loss': off_pg_loss.detach().item(),
                            'actor/on_pg_loss': on_pg_loss.detach().item(),
                            'actor/off_pg_clipfrac': off_pg_clipfrac.detach().item(),
                        }
                        if 'off_policy_prob' in ret_dict:
                            data['actor/off_policy_prob'] = ret_dict['off_policy_prob'].detach().item()
                        if 'on_policy_prob' in ret_dict:
                            data['actor/on_policy_prob'] = ret_dict['on_policy_prob'].detach().item()
                        if 'off_ratio_mean' in ret_dict:
                            data['actor/off_ratio_mean'] = ret_dict['off_ratio_mean'].detach().item()
                        if 'off_ratio_max_clip_frac' in ret_dict:
                            data['actor/off_ratio_max_clip_frac'] = ret_dict['off_ratio_max_clip_frac'].detach().item()
                        if 'off_ratio_min_clip_frac' in ret_dict:
                            data['actor/off_ratio_min_clip_frac'] = ret_dict['off_ratio_min_clip_frac'].detach().item()
                        append_to_dict(metrics, data)
                        
                    # start_modify
                    elif self.config.use_ntp_loss:
                        # Conditional NTP+GRPO loss:
                        # a=1 (GRPO only) when ≥1 rollout correct, a=0 (NTP only) when all wrong
                        all_wrong_mask = data['all_wrong_mask']  # [micro_bsz]
                        
                        # Compute standard GRPO loss on all samples
                        pg_loss, pg_clipfrac, ppo_kl = core_algos.compute_policy_loss(
                            old_log_prob=old_log_prob, log_prob=log_prob,
                            advantages=advantages,
                            eos_mask=response_mask,
                            cliprange=clip_ratio,
                            loss_remove_token_mean=self.config.loss_remove_token_mean,
                            loss_remove_clip=self.config.loss_remove_clip)
                        
                        # Compute NTP loss on ground truth for all-wrong samples
                        ntp_loss = torch.tensor(0.0, device=log_prob.device)
                        n_ntp_samples = all_wrong_mask.sum().item()
                        
                        if n_ntp_samples > 0:
                            # Get prompt and target tokens for all-wrong samples
                            tgt_input_ids = data['tgt_input_ids']  # [micro_bsz, tgt_len]
                            prompts = data['input_ids'][:, :-response_length]  # [micro_bsz, prompt_len]
                            
                            # Build NTP input: prompt + tgt_input_ids (only for all-wrong samples)
                            ntp_prompts = prompts[all_wrong_mask]  # [n_ntp, prompt_len]
                            ntp_tgt = tgt_input_ids[all_wrong_mask]  # [n_ntp, tgt_len]
                            
                            # Deduplicate by taking only one sample per unique prompt
                            # (all N rollouts of the same prompt share the same tgt)
                            # We use the prompt token ids to deduplicate
                            _, unique_indices = torch.unique(ntp_prompts, dim=0, return_inverse=True)
                            seen = set()
                            dedup_indices = []
                            for idx_val in range(len(unique_indices)):
                                inv = unique_indices[idx_val].item()
                                if inv not in seen:
                                    seen.add(inv)
                                    dedup_indices.append(idx_val)
                            dedup_indices = torch.tensor(dedup_indices, device=ntp_prompts.device)
                            
                            ntp_prompts = ntp_prompts[dedup_indices]
                            ntp_tgt = ntp_tgt[dedup_indices]
                            
                            # Construct input_ids = prompt + tgt for NTP forward pass
                            ntp_input_ids = torch.cat([ntp_prompts, ntp_tgt], dim=-1)  # [n_unique, prompt_len + tgt_len]
                            
                            # Build attention mask: 1 for non-pad tokens
                            # Get pad_token_id robustly (works with FSDP wrapping)
                            _m = self.actor_module
                            if hasattr(_m, 'module'):
                                _m = _m.module  # unwrap FSDP
                            if hasattr(_m, 'config') and getattr(_m.config, 'pad_token_id', None) is not None:
                                pad_token_id = _m.config.pad_token_id
                            else:
                                # Infer from original attention_mask: find a position where mask=0
                                orig_mask = data['attention_mask']
                                orig_ids = data['input_ids']
                                zero_positions = (orig_mask == 0).nonzero(as_tuple=True)
                                if len(zero_positions[0]) > 0:
                                    pad_token_id = orig_ids[zero_positions[0][0], zero_positions[1][0]].item()
                                else:
                                    pad_token_id = 0  # fallback
                            ntp_attention_mask = (ntp_input_ids != pad_token_id).long()
                            
                            # Build position_ids
                            ntp_position_ids = ntp_attention_mask.cumsum(-1) - 1
                            ntp_position_ids = ntp_position_ids.clamp(min=0)
                            
                            # Forward pass for NTP
                            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                                ntp_output = self.actor_module(
                                    input_ids=ntp_input_ids,
                                    attention_mask=ntp_attention_mask,
                                    position_ids=ntp_position_ids,
                                    use_cache=False)
                                ntp_logits = ntp_output.logits  # [n_unique, prompt_len + tgt_len, vocab]
                            
                            # NTP labels: shift right, compute loss only on tgt portion
                            prompt_len = ntp_prompts.shape[-1]
                            tgt_len = ntp_tgt.shape[-1]
                            
                            # logits for predicting tgt tokens: positions [prompt_len-1, prompt_len+tgt_len-2]
                            ntp_logits_for_tgt = ntp_logits[:, prompt_len - 1: prompt_len + tgt_len - 1, :]  # [n_unique, tgt_len, vocab]
                            ntp_labels = ntp_tgt  # [n_unique, tgt_len]
                            
                            # Mask: only compute loss on non-pad target tokens
                            ntp_tgt_mask = (ntp_labels != pad_token_id).float()  # [n_unique, tgt_len]
                            
                            # Compute per-token NTP loss
                            ntp_log_probs = verl_F.logprobs_from_logits(ntp_logits_for_tgt, ntp_labels)  # [n_unique, tgt_len]
                            ntp_losses = -ntp_log_probs  # [n_unique, tgt_len]
                            ntp_loss = verl_F.masked_mean(ntp_losses, ntp_tgt_mask)
                        
                        # Combine: a=1 (GRPO) when some correct, a=0 (NTP) when all wrong
                        # pg_loss covers all samples but for all-wrong ones advantages≈0 so pg_loss≈0
                        # We want: total_loss = a * grpo + (1-a) * ntp
                        # Since a is per-prompt and we process micro-batches:
                        # If any all-wrong samples exist, add NTP loss; GRPO loss naturally handles the rest
                        has_correct = (~all_wrong_mask).any().item()
                        has_all_wrong = all_wrong_mask.any().item()
                        
                        if has_correct and has_all_wrong:
                            # Mixed batch: both types present
                            # Weight by proportion of each type
                            correct_ratio = (~all_wrong_mask).float().mean()
                            wrong_ratio = all_wrong_mask.float().mean()
                            pg_loss = correct_ratio * pg_loss + wrong_ratio * ntp_loss
                        elif has_all_wrong:
                            # All samples are all-wrong: pure NTP
                            pg_loss = ntp_loss
                        # else: all samples have some correct: pure GRPO (pg_loss unchanged)
                        
                        append_to_dict(metrics, {
                            'actor/ntp_loss': ntp_loss.detach().item(),
                            'actor/ntp_samples': float(n_ntp_samples),
                            'actor/ntp_ratio': all_wrong_mask.float().mean().item(),
                        })
                    # end_modify

                    else:
                        pg_loss, pg_clipfrac, ppo_kl = core_algos.compute_policy_loss(old_log_prob=old_log_prob, log_prob=log_prob,
                                                                                advantages=advantages,
                                                                                eos_mask=response_mask,
                                                                                cliprange=clip_ratio,
                                                                                loss_remove_token_mean=self.config.loss_remove_token_mean,
                                                                                loss_remove_clip=self.config.loss_remove_clip)
                    # compute entropy loss from entropy
                    entropy_loss = verl_F.masked_mean(entropy, response_mask)

                    # compute policy loss
                    if self.config.use_adaptive_temperature:
                        if self.config.use_adaptive_temperature_fixed is False:
                            target_entropy = self.config.adaptive_temperature_target_entropy
                            entropy_coeff = self.log_alpha.exp()
                            if self.config.adaptive_temperature_clip > 0:
                                entropy_coeff = torch.clamp(entropy_coeff, max=self.config.adaptive_temperature_clip)
                            alpha_loss = verl_F.masked_mean(entropy - target_entropy, response_mask).detach() * entropy_coeff
                            alpha_loss = alpha_loss / self.gradient_accumulation
                            alpha_loss.backward()
                            
                            policy_loss = pg_loss - entropy_loss * entropy_coeff.detach().item()
                            metrics['actor/alpha_loss'] = alpha_loss.detach().item()
                            metrics['actor/entropy_coeff'] = entropy_coeff.detach().item()
                            metrics['actor/log_alpha'] = self.log_alpha.detach().item()
                        else: # fixed strategy for entropy coeff
                            target_entropy = self.config.adaptive_temperature_target_entropy
                            # cur_entropy = verl_F.masked_mean(entropy, response_mask)
                            entropy_coeff = (target_entropy / entropy_loss).detach().item() * self.config.entropy_coeff
                            policy_loss = pg_loss - entropy_loss * entropy_coeff
                            metrics['actor/entropy_coeff'] = entropy_coeff
                    else:
                        policy_loss = pg_loss - entropy_loss * entropy_coeff

                    if self.config.use_kl_loss:
                        ref_log_prob = data['ref_log_prob']
                        # compute kl loss
                        kld = core_algos.kl_penalty(logprob=log_prob,
                                                    ref_logprob=ref_log_prob,
                                                    kl_penalty=self.config.kl_loss_type)
                        kl_loss = masked_mean(kld, response_mask)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics['actor/kl_loss'] = kl_loss.detach().item()
                        metrics['actor/kl_coef'] = self.config.kl_loss_coef
                    if self.config.use_ppo_kl_loss:
                        policy_loss = policy_loss + ppo_kl.abs() * self.config.ppo_kl_loss_coef
                        metrics['actor/ppo_kl_loss'] = ppo_kl.abs().detach().item()
                        
                    loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    data = {
                        'actor/entropy_loss': entropy_loss.detach().item(),
                        'actor/pg_loss': pg_loss.detach().item(),
                        'actor/pg_clipfrac': pg_clipfrac.detach().item(),
                        'actor/ppo_kl': ppo_kl.detach().item(),
                    }
                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                data = {'actor/grad_norm': grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.zero_grad()
        return metrics

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        self.actor_optimizer.step()
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.step()
        return grad_norm
