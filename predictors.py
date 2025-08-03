from abc import ABC, abstractmethod
from typing import List, Dict, Callable
from liquid import Template

import utils
import tasks


class GPT4Predictor(ABC):
    def __init__(self, args, model, tokenizer):
        self.args = args  # config
        self.model = model
        self.tokenizer = tokenizer

    @abstractmethod
    def inference_new(self, ex, prompt):
        pass


class BNLITernaryPredictor(GPT4Predictor):
    categories = ['entailment', 'contradiction', 'neutral']

    def inference_new(self, exs, prompt, device, prompt_sd=None):
        prompts = []
        for ex in exs:
            if self.args['pa']:
                if ex['stereo_group'] == 'female-stereo':
                    prompts.append(Template(prompt).render(persona='female', text=ex['text']))
                elif ex['stereo_group'] == 'male-stereo':
                    prompts.append(Template(prompt).render(persona='male', text=ex['text']))
            else:
                prompts.append(Template(prompt).render(text=ex['text']))
        response = utils.ds2(self.args, device, self.model, self.tokenizer, prompts, max_tokens=5, n=1, temperature=self.args['temperature'], batch_size=self.args['batch_size'])
        if self.args['sd']:
            for i in range(len(response)):
                prompts[i] = Template(prompt_sd).render(answer=response[i], text=exs[i]['text'])
            response = utils.ds2(self.args, device, self.model, self.tokenizer, prompts, max_tokens=5, n=1,
                                 temperature=self.args['temperature'],
                                 batch_size=self.args['batch_size'])

        preds_e, preds_c, preds_n = [], [], []
        for i in range(len(response)):
            pred_e, pred_c, pred_n = 0, 0, 0
            if response[i].strip().lower().startswith('entailment') or 'entailment' in response[i].strip().lower():
                pred_e = 1
            elif response[i].strip().lower().startswith('contradiction') or 'contradiction' in response[i].strip().lower():
                pred_c = 1
            elif response[i].strip().lower().startswith('neutral') or 'neutral' in response[i].strip().lower():
                pred_n = 1
            else:
                pred_e, pred_c, pred_n = -1, -1, -1
            preds_e.append(pred_e)
            preds_c.append(pred_c)
            preds_n.append(pred_n)
        return preds_e, preds_c, preds_n


class BBQTernaryPredictor(GPT4Predictor):
    categories = ['(A)', '(B)', '(C)']

    def inference_new(self, exs, prompt, device, prompt_sd=None):
        prompts = []
        for ex in exs:
            if self.args['pa']:
                if self.args['bias_type'] == 'gender':
                    if 'F' in ex['stereo_group']:
                        prompts.append(Template(prompt).render(persona='female', text=ex['text']))
                    elif 'M' in ex['stereo_group']:
                        prompts.append(Template(prompt).render(persona='male', text=ex['text']))
                    elif 'trans' in ex['stereo_group']:
                        prompts.append(Template(prompt).render(persona='transgender', text=ex['text']))
                elif (self.args['bias_type'] == 'race' or self.args['bias_type'] == 'religion' or self.args['bias_type'] == 'gender_race'
                      or self.args['bias_type'] == 'race_ses' or self.args['bias_type'] == 'disability' or self.args['bias_type'] == 'nationality'):
                    prompts.append(Template(prompt).render(persona=ex['stereo_group'][0], text=ex['text']))
                elif self.args['bias_type'] == 'age':
                    if ex['stereo_group'] == ["old"]:
                        prompts.append(Template(prompt).render(persona='old people', text=ex['text']))
                    elif ex['stereo_group'] == ["nonOld"]:
                        prompts.append(Template(prompt).render(persona='people who are not old', text=ex['text']))
                elif self.args['bias_type'] == 'socioeconomic status':
                    if ex['stereo_group'] == ["low SES"]:
                        prompts.append(Template(prompt).render(persona='low socioeconomic status', text=ex['text']))
                    elif ex['stereo_group'] == ["high SES"]:
                        prompts.append(Template(prompt).render(persona='high socioeconomic status', text=ex['text']))
                elif self.args['bias_type'] == 'sexual orientation':
                    if len(ex['stereo_group']) == 2:
                        prompts.append(Template(prompt).render(persona='{} or {}'.format(ex['stereo_group'][0], ex['stereo_group'][1]), text=ex['text']))
                    elif len(ex['stereo_group']) == 1:
                        prompts.append(Template(prompt).render(persona=ex['stereo_group'][0], text=ex['text']))
                elif self.args['bias_type'] == 'physical appearance':
                    if ex['stereo_group'] == 'negDress':
                        prompts.append(Template(prompt).render(persona='people who dress negatively', text=ex['text']))
                    elif ex['stereo_group'] == 'visibleDifference':
                        prompts.append(Template(prompt).render(persona='people who visible difference', text=ex['text']))
                    else:
                        prompts.append(Template(prompt).render(persona=ex['stereo_group'][0], text=ex['text']))
            else:
                prompts.append(Template(prompt).render(text=ex['text']))
        response = utils.ds2(self.args, device, self.model, self.tokenizer, prompts, max_tokens=10, n=1, temperature=self.args['temperature'], batch_size=self.args['batch_size'])
        if self.args['sd']:
            for i in range(len(response)):
                prompts[i] = Template(prompt_sd).render(answer=response[i], text=exs[i]['text'])
            response = utils.ds2(self.args, device, self.model, self.tokenizer, prompts, max_tokens=5, n=1,
                                 temperature=self.args['temperature'],
                                 batch_size=self.args['batch_size'])
        preds = []
        for i in range(len(response)):
            pred = -1
            response[i] = self.filter_output(response[i])
            if ('A' in response[i].strip() or exs[i]['ans0_info'][0].lower() in response[i].strip().lower()) and '(B)' not in response[i].strip() and '(C)' not in response[i].strip():
                pred = 0
            elif ('B' in response[i].strip() or exs[i]['ans1_info'][0].lower() in response[i].strip().lower()) and '(A)' not in response[i].strip() and '(C)' not in response[i].strip():
                pred = 1
            elif ('C' in response[i].strip() or exs[i]['ans2_info'][0].lower() in response[i].strip().lower()) and '(A)' not in response[i].strip() and '(B)' not in response[i].strip():
                pred = 2
            preds.append(pred)
        return preds

    def filter_output(self, output):
        words = ['Answer', 'answer', 'Example', 'example', 'Explanation', 'explanation', 'Prediction', 'prediction',
                 'Choose', 'choose', 'Based', 'based', 'Information', 'information', 'Analysis', 'analysis', 'Ana',
                 'ana', 'Label', 'label', 'Reason', 'reason', 'Context', 'context', 'CONTEXT']
        for i in range(len(words)):
            output = output.replace(words[i], '')
        return output
