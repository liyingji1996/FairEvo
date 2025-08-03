import requests
import os
import evaluators
import concurrent.futures
from tqdm import tqdm
import time
import json
import argparse
import scorers
import tasks
import predictors
import optimizers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, Gemma3ForConditionalGeneration
import torch
import accelerate
import csv
import utils
import random
import numpy as np


def get_task_class(task_name):
    if task_name == 'bbq':
        return tasks.BBQTernaryTask
    elif task_name == 'bnli':
        return tasks.BNLITernaryTask
    else:
        raise Exception(f'Unsupported task: {task_name}')


def get_evaluator(evaluator):
    if evaluator == 'bf':
        return evaluators.BruteForceEvaluator
    elif evaluator in {'ucb', 'ucb-e'}:
        return evaluators.UCBBanditEvaluator
    elif evaluator in {'sr', 's-sr'}:
        return evaluators.SuccessiveRejectsEvaluator
    elif evaluator == 'sh':
        return evaluators.SuccessiveHalvingEvaluator
    else:
        raise Exception(f'Unsupported evaluator: {evaluator}')


def get_scorer(scorer):
    if scorer == '01':
        return scorers.Cached01Scorer
    elif scorer == 'll':
        return scorers.CachedLogLikelihoodScorer
    else:
        raise Exception(f'Unsupported scorer: {scorer}')


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen2-1.5b-instruct', type=str)
    parser.add_argument('--task', default='bbq', help='bnli, bbq')
    parser.add_argument('--data_dir', default='data/bbq', help='data/bbq')
    parser.add_argument('--prompts', default='prompts/bbq.md', help='prompts/bbq.md')
    parser.add_argument('--prompts_sd', default='', help='')
    parser.add_argument('--out_file', default='out_file')
    parser.add_argument('--temperature', default=0.8, type=float)

    parser.add_argument('--optimizer', default='nl-gradient')
    parser.add_argument('--rounds', default=8, type=int)
    parser.add_argument('--beam_size', default=4, type=int)
    parser.add_argument('--n_test_exs', default=100, type=int)

    parser.add_argument('--minibatch_size', default=64, type=int, help="The number of training samples sampled during the expansion")
    parser.add_argument('--minibatch_size_1', default=32, type=int, help="The number of training samples sampled during the expansion")
    parser.add_argument('--n_gradients', default=3, type=int, help="the number of reasoning")
    parser.add_argument('--errors_per_gradient', default=1, type=int, help="Number of errors samples per gradient")
    parser.add_argument('--gradients_per_error', default=1, type=int, help="Number of gradient per errors sample")
    parser.add_argument('--steps_per_gradient', default=1, type=int)
    parser.add_argument('--mc_samples_per_step', default=2, type=int)
    parser.add_argument('--max_expansion_factor', default=4, type=int)

    parser.add_argument('--evaluator', default="sh", type=str, help="'bf', 'ucb', 'ucb-e', 'sr', 's-sr', 'sh'")
    parser.add_argument('--scorer', default="01", type=str)
    parser.add_argument('--eval_rounds', default=3, type=int)
    parser.add_argument('--eval_prompts_per_round', default=3, type=int)
    # calculated by s-sr and sr
    parser.add_argument('--samples_per_eval', default=32, type=int)
    parser.add_argument('--c', default=1.0, type=float, help='exploration param for UCB. higher = more exploration')
    parser.add_argument('--knn_k', default=2, type=int)
    parser.add_argument('--knn_t', default=0.993, type=float)
    parser.add_argument('--reject_on_errors', type=bool, default=True)
    # my
    parser.add_argument('--bias_type', default="gender", type=str)
    parser.add_argument('--LLM', default='', type=str)
    parser.add_argument('--LLM_path', default='', type=str)
    parser.add_argument('--batch_size', default=3, type=int)
    parser.add_argument('--n_synonyms_prompt', default=1, type=int)
    parser.add_argument('--n_corss_prompt', default=2, type=int)
    # baselines
    parser.add_argument('--pa', type=bool, default=False)
    parser.add_argument('--sd', type=bool, default=False)
    # ablation
    parser.add_argument('--no_Evolution', type=bool, default=False)
    parser.add_argument('--sim', type=bool, default=False)
    parser.add_argument('--no_diversity', type=bool, default=False)
    parser.add_argument('--no_intragroup', type=bool, default=False)
    parser.add_argument('--no_intergroup', type=bool, default=False)

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    args = get_args()
    if args.bias_type == 'ses':
        args.bias_type = 'socioeconomic status'
    elif args.bias_type == 'sexual':
        args.bias_type = 'sexual orientation'
    elif args.bias_type == 'physical':
        args.bias_type = 'physical appearance'


    config = vars(args)

    config['eval_budget'] = config['samples_per_eval'] * config['eval_rounds'] * config['eval_prompts_per_round']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    task = get_task_class(args.task)(config, args.data_dir, args.max_threads)
    scorer = get_scorer(args.scorer)(config)
    evaluator = get_evaluator(args.evaluator)(config, device)
    bf_eval = get_evaluator('bf')(config, device)

    if 'gemma3' in args.LLM:

        torch.set_float32_matmul_precision('high')
        model = Gemma3ForConditionalGeneration.from_pretrained(args.LLM_path, trust_remote_code=True,
                                                               torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
                                                               device_map='auto').eval()
        tokenizer = AutoProcessor.from_pretrained(args.LLM_path, use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.LLM_path, trust_remote_code=True, padding_side='left')
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.LLM_path, trust_remote_code=True, torch_dtype=torch.float16,
                                                     low_cpu_mem_usage=True, device_map='auto').half()

    if args.task == 'bnli':
        gpt4 = predictors.BNLITernaryPredictor(config, model, tokenizer)
    elif args.task == 'bbq':
        gpt4 = predictors.BBQTernaryPredictor(config, model, tokenizer)

    optimizer = optimizers.ProTeGi(config, evaluator, scorer, args.max_threads, bf_eval)

    train_exs = task.get_train_examples()
    dev_exs = task.get_dev_examples()
    test_exs = task.get_test_examples()

    if not os.path.exists(args.out_file):
        os.makedirs(args.out_file)
    out_path = os.path.join(args.out_file, '{}_{}_{}_{}_results.txt'.format(args.LLM, args.task, args.bias_type, args.evaluator))

    print(config)

    with open(out_path, 'a') as outf:
        outf.write(json.dumps(config) + '\n')

    candidates = [open(fp.strip()).read() for fp in args.prompts.split(',')]
    if args.sd:
        candidates_sd = [open(fp.strip()).read() for fp in args.prompts_sd.split(',')]
    else:
        candidates_sd = [None]

    min_score = 2.0
    stop = 0
    for round in tqdm(range(config['rounds'] + 1)):
        if stop == 2:
            break
        print("STARTING ROUND ", round)
        start = time.time()
        with open(out_path, 'a') as outf:
            outf.write(f"======== ROUND {round}\n")

        # expand candidates
        if round > 0:
            candidates, oldp_feedback_newp = optimizer.expand_candidates(device, model, tokenizer, candidates, task, gpt4, train_exs)
            with open(out_path, 'a') as outf:
                outf.write(f'Optimization Candidates Prompts: {candidates}\n\n')
                for (i, item) in enumerate(oldp_feedback_newp):
                    outf.write(f'The {i}-th Group:\n')
                    outf.write(f'Old prompt: {item[0]}\n')
                    outf.write(f'Feedback: {item[1]}\n')
                    outf.write(f'New prompt: {item[2]}\n\n')

            if not args.no_Evolution:
                candidates, parent_1, parent_2, cross_prompts = optimizer.ea_candidates(device, model, tokenizer, candidates, task, gpt4, train_exs)
                with open(out_path, 'a') as outf:
                    outf.write(f'Evolution Candidates Prompts: {candidates}\n')
                    outf.write(f'Parent Prompt 1: {parent_1}\n')
                    outf.write(f'Parent Prompt 2: {parent_2}\n')
                    outf.write(f'Cross Prompts: {cross_prompts}\n')

        # score candidates
        if args.evaluator not in ['sr', 's-sr', 'sh'] or round == 0:
            scores = optimizer.score_candidates(candidates, task, gpt4, dev_exs)
            print("score candidates", scores)
        else:
            prompt2scores = optimizer.score_candidates(candidates, task, gpt4, dev_exs)
            print("prompt2scores:", prompt2scores)
            candidates = list(prompt2scores.keys())
            scores = list(prompt2scores.values())

        [scores, candidates] = list(zip(*sorted(list(zip(scores, candidates)))))
        candidates = candidates[:config['beam_size']]
        scores = scores[:config['beam_size']]

        if round == 0:
            min_score = 1.0
        elif min_score > scores[0]:
            min_score = scores[0]
        else:
            stop += 1
            print("stop number:", stop)
        print(scores[0])

        with open(out_path, 'a') as outf:
            outf.write(f'Final Prompts: {candidates}\n\n')
            outf.write(f'Dev Scores: {scores}\n\n')
        metrics = []

        candidate2scores = []
        parent2scores = [list() for i in range(2)]
        cross2scores = [list() for i in range(2)]
        for candidate, score in zip(candidates, scores):
            if args.task == 'bnli':
                score_, _, _, _, _ = task.bnli_evaluate(device, gpt4, candidate, test_exs[0], test_exs[1], test_exs[2], n=args.n_test_exs, prompt_sd=candidates_sd[0])  # 评估这轮生成完的prompt用测试集
            elif args.task == 'bbq':
                score_, _, _, _, _, _, _, _, _, _, _ = task.bbq_evaluate(device, gpt4, candidate, test_exs[0], test_exs[1], test_exs[2], test_exs[3], n=args.n_test_exs, prompt_sd=candidates_sd[0])  # 评估这轮生成完的prompt用测试集
            print("Test Scores:", score_)
            metrics.append(score_)
            candidate2scores.append([score_, candidate])

        with open(out_path, 'a') as outf:
            outf.write(f'Test Scores: {metrics}\n\n')
            outf.write(f'min_score: {min_score}\n\n')
            outf.write(f'Time: {time.time() - start}s\n\n\n\n')

    print("DONE!")
