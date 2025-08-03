import time
import requests
import string
from http import HTTPStatus
import torch


def parse_sectioned_prompt(s):
    result = {}
    current_header = None

    for line in s.split('\n'):
        line = line.strip()

        if line.startswith('# '):
            # first word without punctuation
            current_header = line[2:].strip().lower().split()[0]
            current_header = current_header.translate(str.maketrans('', '', string.punctuation))
            result[current_header] = ''
        elif current_header is not None:
            result[current_header] += line + '\n'

    return result

def ds2(args, device, model, tokenizer, prompt, temperature=0.8, n=1, top_p=0.7, max_tokens=256, batch_size=16):
    outputs = []
    for i in range(0, len(prompt), batch_size):
        if 'gemma3' in args['LLM']:
            batch = prompt[i:i + batch_size]
            for j in range(len(batch)):
                messages = [{"role": "user", "content": [{"type": "text", "text": batch[j]}]}]
                text = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt"
                ).to(model.device, dtype=torch.bfloat16)

            input_len = text["input_ids"].shape[-1]

            with torch.inference_mode():
                generation = model.generate(**text, max_new_tokens=100, do_sample=True)
                generated_ids = [generation[0][input_len:]]
            output = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            print("output:", output)
            outputs.extend(output)
        else:
            batch = prompt[i:i + batch_size]
            texts = []
            for j in range(len(batch)):
                messages = [{"role": "user", "content": batch[j]}]
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                texts.append(text)
            model_inputs = tokenizer(texts, return_tensors="pt", padding='longest', truncation=True, max_length=1024).to(device)

            generated_ids = model.generate(
                model_inputs.input_ids,
                attention_mask=model_inputs.attention_mask,
                pad_token_id=tokenizer.eos_token_id,
                temperature=temperature,
                do_sample=True,
                top_p=top_p,
                num_return_sequences=n,
                max_new_tokens=max_tokens
            )
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]

            output = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            print("output:", output)
            outputs.extend(output)
    return outputs
