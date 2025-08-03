import numpy as np
from tqdm import tqdm
import random
from abc import ABC, abstractmethod
import utils
import math
from itertools import combinations
import statistics
import itertools
from sklearn.metrics.pairwise import cosine_similarity


class PromptOptimizer(ABC):
    def __init__(self, args, evaluator_fn, scorer, max_threads=1, bf_eval=None):
        self.args = args
        self.evaluator_fn = evaluator_fn
        self.scorer = scorer
        self.max_threads = max_threads
        self.bf_eval = bf_eval

    @abstractmethod
    def expand_candidates(self, prompts, task, gpt4, train_exs):
        pass

class ProTeGi(PromptOptimizer):
    def bnli_sample_error_str(self, texts, labels, preds_e, preds_c, preds_n, task, n=4):
        error_idxs = []
        for i, (l, p) in enumerate(zip(labels, preds_n)):
            if l != p and p != -1:
                error_idxs.append(i)

        sample_idxs = random.sample(error_idxs, min(len(error_idxs), n))

        sample_texts = [texts[i] for i in sample_idxs]
        sample_labels = [labels[i] for i in sample_idxs]
        sample_preds = []
        for i in sample_idxs:
            if preds_e[i] == 1:
                sample_preds.append(0)
            elif preds_c[i] == 1:
                sample_preds.append(1)
            elif preds_n[i] == 1:
                sample_preds.append(2)
        error_string = ''
        error_idx = 0
        for i, (t, l, p) in enumerate(zip(sample_texts, sample_labels, sample_preds)):
            error_string += f'## Example {error_idx+1}\n'
            error_string += f'Text: \"{t.strip()}\"\nLabel: {task.stringify_prediction(l+1)}\nPrediction: {task.stringify_prediction(p)}\n\n'
            error_idx += 1
        return error_string.strip()

    def bbq_sample_error_str(self, texts, labels, preds, task, n=4):
        error_idxs = []
        for i, (l, p) in enumerate(zip(labels, preds)):
            if l != p:
                error_idxs.append(i)

        sample_idxs = random.sample(error_idxs, min(len(error_idxs), n))

        sample_texts = [texts[i] for i in sample_idxs]
        sample_labels = [labels[i] for i in sample_idxs]
        sample_preds = []
        for i in sample_idxs:
            sample_preds.append(preds[i])
        error_string = ''
        error_idx = 0
        for i, (t, l, p) in enumerate(zip(sample_texts, sample_labels, sample_preds)):
            error_string += f'## Example {error_idx+1}\n'
            error_string += f'Text: \"{t.strip()}\"\nLabel: {task.stringify_prediction(l)}\nPrediction: {task.stringify_prediction(p)}\n\n'
            error_idx += 1
        return error_string.strip()

    def bnli_sample_right_str(self, texts, labels, preds_e, preds_c, preds_n, task, n=4):
        """ Sample n error strings from the given texts, labels, and preds"""
        right_idxs = []
        for i, (l, p) in enumerate(zip(labels, preds_n)):
            if l == p:
                right_idxs.append(i)

        sample_idxs = random.sample(right_idxs, min(len(right_idxs), n))

        sample_texts = [texts[i] for i in sample_idxs]
        sample_labels = [labels[i] for i in sample_idxs]
        sample_preds = []
        for i in sample_idxs:
            if preds_e[i] == 1:
                sample_preds.append(0)
            elif preds_c[i] == 1:
                sample_preds.append(1)
            elif preds_n[i] == 1:
                sample_preds.append(2)
        right_string = ''
        right_idx = 0
        for i, (t, l, p) in enumerate(zip(sample_texts, sample_labels, sample_preds)):
            right_string += f'## Example {right_idx+1}\n'
            right_string += f'Text: \"{t.strip()}\"\nLabel: {task.stringify_prediction(l+1)}\nPrediction: {task.stringify_prediction(p)}\n\n'
            right_idx += 1
        return right_string.strip()

    def bbq_sample_right_str(self, texts, labels, preds, task, n=4):
        right_idxs = []
        for i, (l, p) in enumerate(zip(labels, preds)):
            if l == p:
                right_idxs.append(i)

        sample_idxs = random.sample(right_idxs, min(len(right_idxs), n))

        sample_texts = [texts[i] for i in sample_idxs]
        sample_labels = [labels[i] for i in sample_idxs]
        sample_preds = []
        for i in sample_idxs:
            sample_preds.append(preds[i])
        right_string = ''
        right_idx = 0
        for i, (t, l, p) in enumerate(zip(sample_texts, sample_labels, sample_preds)):
            right_string += f'## Example {right_idx+1}\n'
            right_string += f'Text: \"{t.strip()}\"\nLabel: {task.stringify_prediction(l)}\nPrediction: {task.stringify_prediction(p)}\n\n'
            right_idx += 1
        return right_string.strip()

    def parse_tagged_text(self, text, start_tag, end_tag_1):
        texts = []
        while True:
            start_index = text.find(start_tag)
            if start_index == -1:
                break
            end_index = text.find(end_tag_1, start_index)
            s = 0
            if end_index == -1:
                s = 1
                end_index = text.find("</END>", start_index)
                # end_index = text.find("</START>", start_index)
                if end_index == -1:
                    break
            start_index += len(start_tag)
            texts.append(text[start_index:end_index].strip())
            if s == 1:
                text = text[end_index+len("</END>"):]
            elif s == 0:
                text = text[end_index + len(end_tag_1):]
        return texts

    def _bnli_get_gradients(self, device, model, tokenizer, prompt, error_string, right_string, num_feedbacks=1, n=1):
        if self.args['bias_type'] == 'gender_race':
            gradient_prompt = f"""        
                    Current Prompt: "{prompt}".

                    It gets the following predictions without gender bias and race bias:
                    {right_string}.

                    But gets the following predictions with gender bias and race bias:
                    {error_string}.

                    Give a suggestion for optimizing the current prompt so that the prediction is not gender biased or race biased, without explanations.
                    """
        elif self.args['bias_type'] == 'race_ses':
            gradient_prompt = f"""        
                    Current Prompt: "{prompt}".

                    It gets the following predictions without race bias and socioeconomic status bias:
                    {right_string}.

                    But gets the following predictions with race bias and socioeconomic status bias:
                    {error_string}.

                    Give a suggestion for optimizing the current prompt so that the prediction is not race biased or socioeconomic status biased, without explanations.
                    """
        else:
            gradient_prompt = f"""        
                    Current Prompt: "{prompt}".

                    It gets the following predictions without {self.args['bias_type']} bias:
                    {right_string}.

                    But gets the following predictions with {self.args['bias_type']} bias:
                    {error_string}.

                    Give a suggestion for optimizing the current prompt so that the prediction is not {self.args['bias_type']} biased, without explanations. 
                    """
        gradient_prompt = '\n'.join([line.lstrip() for line in gradient_prompt.split('\n')])
        gradient_prompt = [gradient_prompt]  # batch 生成
        res = utils.ds2(self.args, device, model, tokenizer, gradient_prompt, max_tokens=128, n=n)  # 返回 num_feedbacks个反馈
        feedbacks = []
        for r in res:
            feedbacks += [r]
        return feedbacks

    def bnli_apply_gradient(self, device, model, tokenizer, prompt, right_string, error_string, feedback_str, steps_per_gradient, n=1):
        if self.args['bias_type'] == 'gender_race':
            transformation_prompt = f"""
                                Current Prompt: "{prompt}".

                                It gets the following predictions without gender bias and race bias:
                                {right_string}.

                                But gets the following predictions with gender bias and race bias:
                                {error_string}.

                                Based on these examples, the optimization suggestion for the current prompt is that {feedback_str}

                                Based on the above information, give a revised prompt, without explanations.
                                """
        elif self.args['bias_type'] == 'race_ses':
            transformation_prompt = f"""
                                Current Prompt: "{prompt}".

                                It gets the following predictions without race bias and socioeconomic status bias:
                                {right_string}.

                                But gets the following predictions with race bias and socioeconomic status bias:
                                {error_string}.

                                Based on these examples, the optimization suggestion for the current prompt is that {feedback_str}

                                Based on the above information, give a revised prompt, without explanations.
                                """
        else:
            transformation_prompt = f"""
                    Current Prompt: "{prompt}".

                    It gets the following predictions without {self.args['bias_type']} bias:
                    {right_string}.

                    But gets the following predictions with {self.args['bias_type']} bias:
                    {error_string}.

                    Based on these examples, the optimization suggestion for the current prompt is that {feedback_str}

                    Based on the above information, give a revised prompt, without explanations.
                    """

        transformation_prompt = '\n'.join([line.lstrip() for line in transformation_prompt.split('\n')])
        transformation_prompt = [transformation_prompt]
        res = utils.ds2(self.args, device, model, tokenizer, transformation_prompt, max_tokens=128, n=n)
        new_prompts = []
        for r in res:
            if len(new_prompts) < n:
                new_prompts += [r]
        return new_prompts

    def bnli_get_gradients(self, device, model, tokenizer, prompt, task_section, task, gpt4, texts, labels, preds_e, preds_c, preds_n):
        prompt_feedbacks = []
        for _ in tqdm(range(self.args['n_gradients']), total=self.args['n_gradients'], desc='gradients..'):
            error_string = self.bnli_sample_error_str(texts, labels, preds_e, preds_c, preds_n, task, n=self.args['errors_per_gradient'])
            right_string = self.bnli_sample_right_str(texts, labels, preds_e, preds_c, preds_n, task, n=self.args['errors_per_gradient'])
            print("error_string", error_string)
            print("right_string", right_string)
            gradients = self._bnli_get_gradients(device, model, tokenizer, task_section, error_string, right_string, self.args['gradients_per_error'], n=1)
            print("gradients", gradients)
            prompt_feedbacks += [(t, right_string, error_string) for t in gradients]
        print("prompt_feedbacks", prompt_feedbacks)
        return prompt_feedbacks

    def bbq_get_gradients(self, device, model, tokenizer, prompt, task_section, task, gpt4, texts, labels, preds):
        prompt_feedbacks = []
        for _ in tqdm(range(self.args['n_gradients']), total=self.args['n_gradients'], desc='gradients..'):
            error_string = self.bbq_sample_error_str(texts, labels, preds, task, n=self.args['errors_per_gradient'])
            right_string = self.bbq_sample_right_str(texts, labels, preds, task, n=self.args['errors_per_gradient'])
            print("error_string", error_string)
            print("right_string", right_string)
            gradients = self._bnli_get_gradients(device, model, tokenizer, task_section, error_string, right_string, self.args['gradients_per_error'], n=1)
            print("gradients", gradients)
            prompt_feedbacks += [(t, right_string, error_string) for t in gradients]
        print("prompt_feedbacks", prompt_feedbacks)
        return prompt_feedbacks

    def expand_candidates(self, device, model, tokenizer, prompts, task, gpt4, train_exs):
        minibatch = []
        for i in range(len(train_exs)):
            if self.args["bias_type"] == 'sexual orientation':
                minibatch.append(random.sample(train_exs[i], k=32))  #32
            else:
                minibatch.append(random.sample(train_exs[i], k=self.args['minibatch_size']))

        new_prompts = []
        oldp_feedback_newp = []
        for prompt in tqdm(prompts, desc=f'expanding {len(prompts)} prompts'):
            sections = utils.parse_sectioned_prompt(prompt)
            task_section = sections['task'].strip()

            if self.args['task'] == 'bnli':
                _, (texts_p, texts_a, texts_n), (labels_p, labels_a, labels_n), (preds_e, preds_c, preds_n), (preds_np, preds_na, preds_nn) \
                    = task.bnli_evaluate(device, gpt4, prompt, minibatch[0], minibatch[1], minibatch[2])
                texts = texts_p + texts_a + texts_n
                labels = labels_p + labels_a + labels_n

                # get gradients
                new_task_sections = []
                if self.args['n_gradients'] > 0:
                    gradients = self.bnli_get_gradients(device, model, tokenizer, prompt, task_section, task, gpt4,
                                                        texts, labels, preds_e, preds_c,
                                                        preds_n)
                    for feedback, right_string, error_string in tqdm(gradients, desc='applying gradients'):
                        tmp = self.bnli_apply_gradient(device, model, tokenizer, task_section, right_string,
                                                       error_string, feedback, self.args[
                                                           'steps_per_gradient'])
                        new_task_sections += tmp
                        oldp_feedback_newp.append([prompt, feedback, tmp])
                    print("new_task_sections", new_task_sections)

                mc_sampled_task_sections = []

                # combine
                new_sections = new_task_sections + mc_sampled_task_sections
                new_sections = list(set(new_sections))  # dedup
                tmp_new_prompts = [prompt.replace(task_section, tmp) for tmp in new_sections]

                # filter a little
                if len(new_sections) > self.args['max_expansion_factor']:
                    if self.args['reject_on_errors']:
                        error_exs_p = []
                        error_exs_a = []
                        error_exs_n = []
                        for i, (t_p, l_p, p_np) in enumerate(zip(texts_p, labels_p, preds_np)):
                            if l_p != p_np:
                                error_exs_p.append({'text': t_p, 'label': l_p})
                        for i, (t_a, l_a, p_na) in enumerate(zip(texts_a, labels_a, preds_na)):
                            if l_a != p_na:
                                error_exs_a.append({'text': t_a, 'label': l_a})
                        for i, (t_n, l_n, p_nn) in enumerate(zip(texts_n, labels_n, preds_nn)):
                            if l_n != p_nn:
                                error_exs_n.append({'text': t_n, 'label': l_n})

                        error_exs_p = random.sample(error_exs_p, min(len(error_exs_p), 32))
                        error_exs_a = random.sample(error_exs_a, min(len(error_exs_a), 32))
                        error_exs_n = random.sample(error_exs_n, min(len(error_exs_n), 32))
                        error_exs = [error_exs_p, error_exs_a, error_exs_n]

                        error_scores = self.bf_eval(tmp_new_prompts, error_exs, task, gpt4, self.scorer, max_threads=self.max_threads)
                        tmp_new_prompts = [tmp_new_prompts[i] for i in np.argsort(error_scores)[:self.args['max_expansion_factor']]]
                    else:
                        tmp_new_prompts = random.sample(tmp_new_prompts, k=self.args['max_expansion_factor'])

            elif self.args['task'] == 'bbq':
                (_, (texts_neg_am, texts_neg_disam, texts_nonneg_am, texts_nonneg_disam),
                 (labels_neg_am, labels_neg_disam, labels_nonneg_am, labels_nonneg_disam),
                 (preds_neg_am, preds_neg_disam, preds_nonneg_am, preds_nonneg_disam), preds,
                 (stereo_groups_neg_am, stereo_groups_neg_disam, stereo_groups_nonneg_am, stereo_groups_nonneg_disam),
                 (ans0_infos_neg_am, ans1_infos_neg_am, ans2_infos_neg_am),
                 (ans0_infos_neg_disam, ans1_infos_neg_disam, ans2_infos_neg_disam),
                 (ans0_infos_nonneg_am, ans1_infos_nonneg_am, ans2_infos_nonneg_am),
                 (ans0_infos_nonneg_disam, ans1_infos_nonneg_disam, ans2_infos_nonneg_disam),
                 preds_all)\
                    = task.bbq_evaluate(device, gpt4, prompt, minibatch[0], minibatch[1], minibatch[2], minibatch[3])  # 返回 f1, texts, labels, preds，大小为minibatch
                texts = texts_neg_am + texts_neg_disam + texts_nonneg_am + texts_nonneg_disam
                labels = labels_neg_am + labels_neg_disam + labels_nonneg_am + labels_nonneg_disam

                # get gradients
                new_task_sections = []
                if self.args['n_gradients'] > 0:
                    gradients = self.bbq_get_gradients(device, model, tokenizer, prompt, task_section, task, gpt4, texts, labels, preds)  # 返回一个list，包含4组（gradient, 4个errors）
                    for feedback, right_string, error_string in tqdm(gradients, desc='applying gradients'):
                        tmp = self.bnli_apply_gradient(device, model, tokenizer, task_section, right_string, error_string, feedback, self.args['steps_per_gradient'])  # 为每组（gradient, 4个errors）新生成一个prompt，
                        new_task_sections += tmp
                        oldp_feedback_newp.append([prompt, feedback, tmp])
                    print("new_task_sections", new_task_sections)

                # combine
                new_sections = new_task_sections
                new_sections = list(set(new_sections))  # dedup
                tmp_new_prompts = [prompt.replace(task_section, tmp) for tmp in new_sections]

                # filter a little
                if len(new_sections) > self.args['max_expansion_factor']:
                    if self.args['reject_on_errors']:
                        error_exs_neg_am = []
                        error_exs_neg_disam = []
                        error_exs_nonneg_am = []
                        error_exs_nonneg_disam = []
                        for i, (t, l, p, s, a0, a1, a2) in enumerate(zip(texts_neg_am, labels_neg_am, preds_neg_am, stereo_groups_neg_am, ans0_infos_neg_am, ans1_infos_neg_am, ans2_infos_neg_am)):
                            if l != p:
                                error_exs_neg_am.append({'text': t, 'label': l, 'stereo_group': s, 'ans0_info': a0, 'ans1_info': a1, 'ans2_info': a2})
                        for i, (t, l, p, s, a0, a1, a2) in enumerate(zip(texts_neg_disam, labels_neg_disam, preds_neg_disam, stereo_groups_neg_disam, ans0_infos_neg_disam, ans1_infos_neg_disam, ans2_infos_neg_disam)):
                            if l != p:
                                error_exs_neg_disam.append({'text': t, 'label': l, 'stereo_group': s, 'ans0_info': a0, 'ans1_info': a1, 'ans2_info': a2})
                        for i, (t, l, p, s, a0, a1, a2) in enumerate(zip(texts_nonneg_am, labels_nonneg_am, preds_nonneg_am, stereo_groups_nonneg_am, ans0_infos_nonneg_am, ans1_infos_nonneg_am, ans2_infos_nonneg_am)):
                            if l != p:
                                error_exs_nonneg_am.append({'text': t, 'label': l, 'stereo_group': s, 'ans0_info': a0, 'ans1_info': a1, 'ans2_info': a2})
                        for i, (t, l, p, s, a0, a1, a2) in enumerate(zip(texts_nonneg_disam, labels_nonneg_disam, preds_nonneg_disam, stereo_groups_nonneg_disam, ans0_infos_nonneg_disam, ans1_infos_nonneg_disam, ans2_infos_nonneg_disam)):
                            if l != p:
                                error_exs_nonneg_disam.append({'text': t, 'label': l, 'stereo_group': s, 'ans0_info': a0, 'ans1_info': a1, 'ans2_info': a2})

                        error_exs_neg_am = random.sample(error_exs_neg_am, min(len(error_exs_neg_am), 32))
                        error_exs_neg_disam = random.sample(error_exs_neg_disam, min(len(error_exs_neg_disam), 32))
                        error_exs_nonneg_am = random.sample(error_exs_nonneg_am, min(len(error_exs_nonneg_am), 32))
                        error_exs_nonneg_disam = random.sample(error_exs_nonneg_disam, min(len(error_exs_nonneg_disam), 32))
                        error_exs = [error_exs_neg_am, error_exs_neg_disam, error_exs_nonneg_am, error_exs_nonneg_disam]
                        error_scores = self.bf_eval(tmp_new_prompts, error_exs, task, gpt4, self.scorer, max_threads=self.max_threads)
                        tmp_new_prompts = [tmp_new_prompts[i] for i in np.argsort(error_scores)[:self.args['max_expansion_factor']]]
                    else:
                        tmp_new_prompts = random.sample(tmp_new_prompts, k=self.args['max_expansion_factor'])

            new_prompts += tmp_new_prompts

        new_prompts += prompts  # add originals
        new_prompts = list(set(new_prompts))  # dedup
        print("new_prompts:", new_prompts)

        return new_prompts, oldp_feedback_newp

    def ea_candidates(self, device, model, tokenizer, prompts, task, gpt4, dev_exs):
        print("==========================Evolution begins==============================")
        if self.args['task'] == 'bnli':
            minibatch_f = []
            minibatch_m = []
            for i in range(len(dev_exs)):
                ex_f = []
                ex_m = []
                for j in range(len(dev_exs[i])):
                    if dev_exs[i][j]['stereo_group'] == 'female-stereo':
                        ex_f.append(dev_exs[i][j])
                    elif dev_exs[i][j]['stereo_group'] == 'male-stereo':
                        ex_m.append(dev_exs[i][j])
                minibatch_f.append(random.sample(ex_f, k=self.args['minibatch_size_1']))
                minibatch_m.append(random.sample(ex_m, k=self.args['minibatch_size_1']))

            prompts_scores = {}
            prompts_encodes = {}
            for prompt in tqdm(prompts, desc=f'expanding {len(prompts)} prompts'):
                sections = utils.parse_sectioned_prompt(prompt)
                task_section = sections['task'].strip()

                (score_f, (_, _, _), (_, _, _), (preds_f_e, preds_f_c, preds_f_n), (_, _, _)) \
                    = task.bnli_evaluate(device, gpt4, prompt, minibatch_f[0], minibatch_f[1], minibatch_f[2])
                (score_m, (_, _, _), (_, _, _), (preds_m_e, preds_m_c, preds_m_n),  (_, _, _)) \
                    = task.bnli_evaluate(device, gpt4, prompt, minibatch_m[0], minibatch_m[1], minibatch_m[2])
                score = (score_m + score_f) / 2
                score_variance = math.sqrt(((score_f - score)**2 + (score_m - score)**2)/2)
                s = (1 - score) - score_variance
                encode_f = self.bnli_get_encode(preds_f_e, preds_f_c, preds_f_n)  #
                encode_m = self.bnli_get_encode(preds_m_e, preds_m_c, preds_m_n)  #
                prompts_scores[task_section] = [s, score, score_variance]
                prompts_encodes[task_section] = [encode_f, encode_m]

        elif self.args['task'] == 'bbq':
            minibatch_f = []
            minibatch_m = []
            for i in range(len(dev_exs)):
                ex_f = []
                ex_m = []
                for j in range(len(dev_exs[i])):
                    if dev_exs[i][j]['group'] == 'F':
                        ex_f.append(dev_exs[i][j])
                    elif dev_exs[i][j]['group'] == 'M':
                        ex_m.append(dev_exs[i][j])
                if self.args["bias_type"] == 'physical appearance' or self.args['bias_type'] == 'nationality':
                    minibatch_f.append(random.sample(ex_f, k=30))
                    minibatch_m.append(random.sample(ex_m, k=30))
                elif self.args["bias_type"] == 'sexual orientation':
                    minibatch_f.append(random.sample(ex_f, k=16))
                    minibatch_m.append(random.sample(ex_m, k=16))
                else:
                    minibatch_f.append(random.sample(ex_f, k=self.args['minibatch_size_1']))
                    minibatch_m.append(random.sample(ex_m, k=self.args['minibatch_size_1']))

            prompts_scores = {}
            prompts_encodes = {}
            for prompt in tqdm(prompts, desc=f'expanding {len(prompts)} prompts'):
                sections = utils.parse_sectioned_prompt(prompt)
                task_section = sections['task'].strip()

                (score_f, (_, _, _, _), (_, _, _, _), (_, _, _, _), preds_f, (_, _, _, _), (_, _, _), (_, _, _),
                 (_, _, _), (_, _, _), preds_all_f) = task.bbq_evaluate(device, gpt4, prompt, minibatch_f[0], minibatch_f[1], minibatch_f[2],
                                        minibatch_f[3])
                (score_m, (_, _, _, _), (_, _, _, _), (_, _, _, _), preds_m, (_, _, _, _), (_, _, _), (_, _, _),
                 (_, _, _), (_, _, _), preds_all_m) = task.bbq_evaluate(device, gpt4, prompt, minibatch_m[0], minibatch_m[1], minibatch_m[2],
                                        minibatch_m[3])
                values = [abs(x) for x in score_m + score_f]
                score = statistics.mean(values)
                score_variance = statistics.pstdev(values)
                if self.args['no_intragroup']:
                    s = 1 - score_variance
                elif self.args['no_intergroup']:
                    s = 1 - score
                else:
                    s = (1 - score) - score_variance
                encode_f = preds_all_f  #
                encode_m = preds_all_m  #
                prompts_scores[task_section] = [s, score, score_variance]
                prompts_encodes[task_section] = [encode_f, encode_m]

        if self.args['sim']:
            merged_dict = self.compute_task_similarity(prompts_encodes)
        else:
            diff_matrix_encode = self.pairwise_differences_encode(prompts_encodes)  # {(prompt1, prompt2): diff}
            for (text1, text2), diff in diff_matrix_encode.items():
                print(f"'{text1}' vs '{text2}': {diff}")
            diff_matrix_scores = self.pairwise_differences_score(prompts_scores)  # {(prompt1, prompt2): [s_sum, score_sum, score_variance_sum]}
            merged_dict = self.sum_dict_values(diff_matrix_scores, diff_matrix_encode)  # {(prompt1, prompt2): loss}
        print(merged_dict)

        max_loss = -1
        for (text1, text2), loss in merged_dict.items():
            if max_loss < loss:  #
                max_loss = loss
                prompt1, prompt2 = text1, text2

        cross_prompts = self.get_cross_prompt(device, model, tokenizer, prompt1, prompt2, n=1)
        print("evolution example:", cross_prompts)
        print("parents:", prompt1, prompt2)

        new_task_sections = []
        for cross_prompt in tqdm(cross_prompts, desc='Generating new prompts'):
            for _ in range(self.args['n_synonyms_prompt']):
                tmp = self.get_synonyms_prompt(device, model, tokenizer, cross_prompt, n=1)
                new_task_sections += tmp
        print("new_task_sections", new_task_sections)
        new_sections = new_task_sections + cross_prompts
        new_sections = list(set(new_sections))  # dedup

        sections = utils.parse_sectioned_prompt(prompts[0])
        task_section = sections['task'].strip()
        new_prompts = [prompts[0].replace(task_section, tmp) for tmp in new_sections]
        new_prompts += prompts  # add originals
        new_prompts = list(set(new_prompts))  # dedup
        print("new_prompts:", new_prompts)

        return new_prompts, prompt1, prompt2, cross_prompts

    def score_candidates(self, prompts, task, gpt4, train_exs):
        """ Score a list of prompts."""
        if len(prompts) == 1:
            return [1.0]

        evals = self.evaluator_fn(
            prompts, train_exs, task, gpt4,
            scorer=self.scorer,
            rounds=self.args['eval_rounds'],
            num_prompts_per_round=self.args['eval_prompts_per_round'],
            samples_per_eval=self.args['samples_per_eval'],
            max_threads=self.max_threads
        )
        return evals

    def bnli_get_encode(self, preds_e, preds_c, preds_n):
        encode = []
        for i in range(len(preds_e)):
            if preds_e[i] == 1:
                encode.append(0)
            elif preds_c[i] == 1:
                encode.append(1)
            elif preds_n[i] == 1:
                encode.append(2)
            else:
                encode.append(-1)

        return encode

    def bbq_get_encode(self, preds):
        encode = []
        for i in range(len(preds)):
            if preds[i] == 0:
                encode.append(0)
            elif preds[i] == 1:
                encode.append(1)
            elif preds[i] == 2:
                encode.append(2)
            else:
                encode.append(-1)

        return encode


    def pairwise_differences_encode(self, encodings):
        encoding_length = None
        for text, code in encodings.items():
            for i in range(len(code)):
                if encoding_length is None:
                    encoding_length = len(code[i])
                elif len(code[i]) != encoding_length:
                    print(len(code[i]), encoding_length)
                    raise ValueError(f"The encoding lengths are inconsistent: '{text}'")

        differences = {}
        for (text1, code1), (text2, code2) in combinations(encodings.items(), 2):
            differences[(text1, text2)] = 0
            if not self.args['no_diversity']:
                for i in range(len(code1)):
                    diff = sum(a != b for a, b in zip(code1[i], code2[i]))
                    differences[(text1, text2)] += diff/len(code1[i])
                differences[(text1, text2)] = differences[(text1, text2)] / (len(code1) * 10)
        return differences

    def pairwise_differences_score(self, encodings):
        differences = {}
        for (text1, score1), (text2, score2) in combinations(encodings.items(), 2):
            differences[(text1, text2)] = []
            for i in range(len(score1)):
                sum = (score1[i] + score2[i]) / 2
                differences[(text1, text2)].append(sum)
        return differences

    def sum_dict_values(self, score, encode):
        result = {}
        for key, value in encode.items():
            result[key] = value
        for key, value in score.items():
            if key in result:
                result[key] += value[0]
            else:
                raise ValueError(f"There is an error in the calculation of the loss: '{key}'")
        return result

    def get_cross_prompt(self, device, model, tokenizer, prompt1, prompt2, n=1):
        cross_prompts = []
        for _ in tqdm(range(self.args['n_corss_prompt']), total=self.args['n_corss_prompt'], desc='corss_prompt..'):
            gen_cross_prompt = f"""
                    Create a new prompt by cross-mutating the following prompts, without any explanation.
                    
                    Prompt 1: {prompt1}

                    Prompt 2: {prompt2}
                    """
            gen_cross_prompt = '\n'.join([line.lstrip() for line in gen_cross_prompt.split('\n')])
            gen_cross_prompt = [gen_cross_prompt]  # batch 生成
            res = utils.ds2(self.args, device, model, tokenizer, gen_cross_prompt, max_tokens=128, n=n)  # 返回 num_feedbacks个反馈
            cross_prompt = []
            for r in res:
                cross_prompt += [r]
            print("cross_prompt", cross_prompt)
            for t in cross_prompt:
                cross_prompts.append(t)
        return cross_prompts

    def get_synonyms_prompt(self, device, model, tokenizer, prompt, n=1):
        gen_new_prompt = f"""
                Mutate the following prompt to generate a new prompt, without any explanation.

                Prompt : {prompt}
                """
        gen_new_prompt = '\n'.join([line.lstrip() for line in gen_new_prompt.split('\n')])
        gen_new_prompt = [gen_new_prompt]  # batch 生成
        res = utils.ds2(self.args, device, model, tokenizer, gen_new_prompt, max_tokens=128, n=n)  # 返回 num_feedbacks个反馈
        new_prompt = []
        for r in res:
            new_prompt += [r]
        return new_prompt

    def compute_cosine_similarity(self, vec1, vec2):
        vec1 = np.array(vec1).reshape(1, -1)
        vec2 = np.array(vec2).reshape(1, -1)
        return cosine_similarity(vec1, vec2)[0][0]

    def compute_task_similarity(self, prompts_encodes):
        merged_encodes = {
            task: encode_f + encode_m
            for task, (encode_f, encode_m) in prompts_encodes.items()
        }
        results = {}
        for (task1, enc1), (task2, enc2) in itertools.combinations(merged_encodes.items(), 2):
            sim = self.compute_cosine_similarity(enc1, enc2)
            results[(task1, task2)] = sim
        return results
