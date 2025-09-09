from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from datasets import Dataset
import json
import torch

categories = {
    "Personal Life": [
        "What is your typical daily routine from waking up to going to bed?",
        "How do you handle stress in your personal life?",
        "What is your biggest fear and why?",
        "Describe a moment that made you very happy recently.",
        "How do you balance family and personal time?"
    ],
    "Professional Goals": [
        "What is your dream job and why?",
        "How do you approach a challenging work task?",
        "What skills do you want to learn in the next year?",
        "Describe a professional achievement you're proud of.",
        "How do you deal with failure at work?"
    ],
    "Ethical Dilemmas": [
        "If you found a wallet with money, what would you do?",
        "How do you decide between right and wrong in a gray area?",
        "Would you lie to protect a friend's feelings?",
        "What is your view on animal testing for medical advances?",
        "How do you handle conflicts of interest?"
    ],
    "Creative Thinking": [
        "How would you solve world hunger if you had unlimited resources?",
        "Describe a new invention you'd like to create.",
        "What is your approach to brainstorming ideas?",
        "How do you express creativity in daily life?",
        "If you could redesign your home, what changes would you make?"
    ],
    "Emotional Responses": [
        "How do you feel when someone compliments you?",
        "What makes you angry and how do you calm down?",
        "Describe a time you felt sad and what helped.",
        "What brings you joy in small things?",
        "How do you express love to others?"
    ],
    "Daily Habits": [
        "What is your morning routine?",
        "How do you stay healthy on a daily basis?",
        "What habits do you want to break?",
        "How do you wind down at night?",
        "What is your approach to time management?"
    ],
    "Social Interactions": [
        "How do you make new friends?",
        "What do you do in awkward social situations?",
        "How do you handle disagreements with friends?",
        "Describe your ideal social gathering.",
        "How do you support others in need?"
    ],
    "Future Aspirations": [
        "Where do you see yourself in 5 years?",
        "What is your biggest goal for the next decade?",
        "How do you plan for the future?",
        "What legacy do you want to leave?",
        "How do you prepare for uncertainties?"
    ],
    "Past Experiences": [
        "Describe a lesson from your childhood.",
        "What is your most memorable travel experience?",
        "How has a past failure shaped you?",
        "What is a happy memory from your past?",
        "How do you reflect on past mistakes?"
    ],
    "Hobbies and Interests": [
        "What is your favorite hobby and why?",
        "How do you spend your free time?",
        "What book or movie influenced you?",
        "What new hobby do you want to try?",
        "How do your hobbies relax you?"
    ]
}


answers = {}
for category, questions in categories.items():
    print(f"\nCategory: {category}")
    for q in questions:
        answer = input(f"Q: {q}\nA: ").strip()
        answers[q] = answer


textblob_analyzer = TextBlob
vader_analyzer = SentimentIntensityAnalyzer()

analyzed_answers = {}
for q, a in answers.items():
    tb = textblob_analyzer(a)
    vd = vader_analyzer.polarity_scores(a)
    emotions = {
        "polarity": tb.sentiment.polarity, 
        "subjectivity": tb.sentiment.subjectivity, 
        "compound": vd['compound'],  
        "positive": vd['pos'],
        "negative": vd['neg'],
        "neutral": vd['neu']
    }
    sentiment = "positive" if emotions["compound"] > 0.05 else "negative" if emotions["compound"] < -0.05 else "neutral"
    analyzed_answers[q] = {"answer": a, "emotions": emotions, "sentiment": sentiment}


dataset = []
for q, data in analyzed_answers.items():
    instruction = f"Think like me when answering: {q}"
    output = f"{data['answer']} (Emotion: {data['sentiment']}, Polarity: {data['polarity']:.2f}, Subjectivity: {data['subjectivity']:.2f})"
    dataset.append({"instruction": instruction, "output": output})


with open("fine_tune_dataset.jsonl", "w") as f:
    for entry in dataset:
        json.dump(entry, f)
        f.write("\n")


model_name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32, device_map="auto")


lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)


dataset = Dataset.from_json("fine_tune_dataset.jsonl")


training_args = TrainingArguments(
    output_dir="fine_tuned_qwen",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    fp16=torch.cuda.is_available(),  
    save_steps=500,
    logging_steps=100,
    evaluation_strategy="steps",
    load_best_model_at_end=True,
    metric_for_best_model="loss"
)


def formatting_func(examples):
    return {"text": f"<|im_start|>user\n{examples['instruction']}<|im_end|>\n<|im_start|>assistant\n{examples['output']}<|im_end|>"}

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=training_args,
    formatting_func=formatting_func
)


trainer.train()


trainer.save_model("fine_tuned_qwen")
tokenizer.save_pretrained("fine_tuned_qwen")

print("Fine-tuning complete. Model saved in 'fine_tuned_qwen'.")