from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import BitsAndBytesConfig


def get_my_dataset(root_dir: Path):
    data_files = {
        'train': str(root_dir / 'data/keywords_data_train.jsonl'),
        'test': str(root_dir / 'data/keywords_data_test.jsonl')
    }
    # dataset_dict['train'][0]
    # {'conversation_id': 501,
    #  'category': 'dialogue',
    #  'conversation': [{'human': '高氟铍矿石在熔炼过程中配入氢氧化铝来脱除其中的氟.结果表明,在配入5％Na2CO3、9.3％Al(OH)3、1400～1500℃熔炼20 min的情况下,BeO回收率达到96％以上,脱氟效果良好(铍玻璃F/BeO能控制在15％以内).为高氟铍矿石的工业应用探索出新的冶炼途径.\n找出上文中的关键词',
    #    'assistant': '高氟铍矿;配料;熔炼;回收率;脱氟率'}],
    #  'dataset': 'psychology'}
    dataset_dict = load_dataset('json', data_files=data_files)

    def map_func(example):
        conversation = example['conversation']
        messages = []
        for item in conversation:
            messages.append({'role': 'user', 'content': item['human']})
            messages.append({'role': 'assistant', 'content': item['assistant']})
        return {'messages': messages}

    dataset_dict = dataset_dict.map(map_func, batched=False,
                                    remove_columns=['conversation_id', 'conversation', 'category', 'dataset'])
    return dataset_dict


def get_my_model(model_name: str, quantization_config: BitsAndBytesConfig = None):
    # 加载model 和tokenizer
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 1. 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # 2. 构造加载参数
    model_kwargs: dict[str, Any] = {
        "torch_dtype": "auto",
        "device_map": "auto",
        "trust_remote_code": True,
        "quantization_config": quantization_config  # 自动处理有无
    }

    # 3. 加载模型
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    print(model.get_memory_footprint())

    # 4. ✅ 关键：如果是量化模型，必须做 kbit 训练准备
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)
        print(model.get_memory_footprint())

    return model, tokenizer


def get_my_sft_config(sft_output_dir: str):
    # 定义训练参数 和训练器
    from trl import SFTConfig

    # 5、构造SFTConfig对象
    training_args = SFTConfig(
        output_dir=sft_output_dir,
        per_device_train_batch_size=3,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        max_steps=3000,
        # 日志
        logging_steps=100,

        report_to=["tensorboard"],
        # 显存优化相关:
        bf16=True,  # 混合精度
        gradient_checkpointing=True,  # 梯度检查点
        activation_offloading=True,  # CPU 卸载
        # 保存相关
        save_strategy="steps",
        save_steps=300,
        # 评估相关
        eval_steps=300,
        eval_strategy="steps",
        metric_for_best_model="eval_loss",
        load_best_model_at_end=True,
        greater_is_better=False,
        max_length=2500,

        chat_template_path="HuggingFaceTB/SmolLM3-3B",
        assistant_only_loss=True
    )
    return training_args


if __name__ == '__main__':
    dataset_dict = get_my_dataset(Path(r"D:\github\llm"))
    print(dataset_dict['train'][0])

    # get_model
    model_name = "Qwen/Qwen3-0.6B"
    model, tokenizer = get_my_model(model_name)
    for name, module in model.named_modules():
        print(name, module)
