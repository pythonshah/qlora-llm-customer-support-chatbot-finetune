# 🤖 Customer Support Chatbot — QLoRA Fine-Tuning

A portfolio project fine-tuning **Llama-3.2-3B-Instruct** on real customer-support
data using **QLoRA** (4-bit quantization + LoRA), trained end-to-end on a **free
Google Colab T4 GPU**.

The notebook loads a base instruction-tuned LLM in 4-bit precision, attaches
trainable LoRA adapters, fine-tunes it on a subset of a real customer-support
dataset, and compares the model's answers **before vs after** fine-tuning.

---

## 📌 Project overview

| | |
|---|---|
| **Base model** | [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) (3B params) |
| **Fine-tuning method** | QLoRA (4-bit NF4 quantization + LoRA adapters via PEFT) |
| **Dataset** | [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) — 2,000-sample random subset (1,800 train / 200 eval) |
| **Hardware** | Free Colab T4 GPU (15.6 GB VRAM) |
| **Trainable parameters** | 24,313,856 out of 3,237,063,680 total (**0.75%**) — the whole point of LoRA |
| **Training time** | ~35 minutes (2,078 seconds) for 2 epochs |
| **Final training loss** | **0.784** |

---

## 🏋️ Training results

**Trainer output:**
```
TrainOutput(
    global_step=226,
    training_loss=0.7839192268067756,
    metrics={
        'train_runtime': 2078.5728,
        'train_samples_per_second': 1.732,
        'train_steps_per_second': 0.109,
        'total_flos': 1.3781659793965056e+16,
        'train_loss': 0.7839192268067756,
        'epoch': 2.0
    }
)
```

**Loss curve:**

![Training loss curve](results/training_loss_curve.png)

---

## 🔍 Before vs. after fine-tuning

Same three held-out prompts (not seen during training), run through the raw
base model and then again through the fine-tuned model.

### Q: "My package arrived damaged, what should I do?"

**Before (base model):**
> If your package arrived damaged, there are several steps you can take to resolve the issue... 1. Check the packaging and shipping documentation... 2. Contact the shipping carrier (e.g., UPS, FedEx, USPS)...

**After (fine-tuned):**
> I'm sorry to hear that your package arrived damaged. We understand the frustration and disappointment this may have caused. To assist you in resolving this issue, we kindly request you to provide us with the following information: 1. The {{Tracking Number}} or {{Order Number}} of your package. 2. A detailed description of the damage observed...

### Q: "How do I apply a promo code that keeps saying invalid?"

**Before (base model):**
> Frustrating! Don't worry, I'm here to help. Here are some common reasons why a promo code might be rejected... 1. Typos... 2. Expiration... 3. Code type...

**After (fine-tuned):**
> I'm sorry to hear that you're encountering issues with applying a promo code that keeps displaying as "invalid". Let's troubleshoot this together: 1. Double-check the promo code... 2. Check the promo code's validity... 4. Contact customer support...

### Q: "Can I get an invoice for my last order for expense reporting?"

**Before (base model):**
> I'm happy to help you with that! However, I don't have access to your order information... I'm a large language model, I don't have the ability to store or access personal data.

**After (fine-tuned):**
> I'll do my best! I completely understand your need for an invoice to support your expense reporting for your last order. Let me quickly retrieve the invoice for you...

Full raw output is saved in [`results/before_after_raw.txt`](results/before_after_raw.txt).

**What this shows:** the base model gives generic, hedging answers ("I don't have access to your data, I'm just a language model"), while the fine-tuned model consistently adopts the **first-person, brand-voice, action-oriented support agent tone** that's characteristic of the Bitext training data — including its habit of using `{{Tracking Number}}`-style entity placeholders, which is a known trait of that dataset.

---

## ⚠️ Known limitations (honest notes, not hidden)

- **Placeholder artifacts**: the Bitext dataset uses `{{Entity}}`-style placeholders (e.g. `{{Tracking Number}}`, `{{Account Type}}`) instead of real values — the fine-tuned model picked this up too, which is accurate to the training data but would need a placeholder-filling step for production use.
- **Occasional repeated end-of-sequence tokens**: on the third test prompt, the fine-tuned model's generation trails off into repeated `</s>` tokens — a sign that 2 epochs on a 2,000-sample subset is somewhat undertrained for longer completions. Training on the full ~27K-row dataset (see "Next steps" below) would likely fix this.
- **2,000-sample subset only**: used to keep the free-tier training run fast (~35 min); results would improve with more data and/or more epochs.

---

## 🛠️ A real API compatibility issue I hit (and fixed)

While running this on Colab, `trl`'s `SFTTrainer`/`SFTConfig` broke with:
```
TypeError: SFTConfig.__init__() got an unexpected keyword argument 'max_seq_length'
```
This happens because `trl` renamed/removed `max_seq_length` from `SFTConfig`
starting around v0.16 (in favor of `max_length`), and the installed Colab
environment pulled in a newer `trl`/`transformers`/`peft`/`bitsandbytes`
combination than the notebook was originally written against — a common
pain point with fast-moving ML libraries.

**Fix applied:** pinned known-compatible versions and swapped `SFTTrainer`
for a plain Hugging Face `Trainer` with manual tokenization and a custom
data collator (masks padding tokens with `-100` so they don't contribute to
the loss) — this sidesteps the `trl` API churn entirely while training
exactly the same LoRA adapter.

```
transformers==4.36.0
accelerate==0.25.0
peft==0.7.1
bitsandbytes==0.41.3
trl==0.8.6
```

See `requirements.txt` for the full pinned list, and the `## Step 8` cell in
the notebook for the working `Trainer`-based training loop.

---

## 🚀 How to run this yourself

1. Open `customer_support_chatbot_finetune.ipynb` in Google Colab.
2. `Runtime → Change runtime type → T4 GPU`.
3. Add your Hugging Face token as a Colab **Secret** named `HF_TOKEN` (🔑 icon
   in the left sidebar) — needed because `Llama-3.2-3B-Instruct` is gated.
   Accept the license at the [model page](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) first.
4. `Runtime → Run all`.
5. The notebook installs dependencies (with the pinned, working versions
   above), loads the data, trains, saves the LoRA adapter to `./lora_adapter`,
   prints the before/after comparison, launches a **Gradio chat demo**
   (temporary public link, valid up to ~1 week), and plots the loss curve.

---

## 📁 Repo structure

```
.
├── customer_support_chatbot_finetune.ipynb   # full, already-executed notebook
├── requirements.txt                          # pinned, known-working dependency versions
├── results/
│   ├── training_loss_curve.png               # actual loss curve from this run
│   └── before_after_raw.txt                  # full before/after generation text
├── LICENSE
└── README.md
```

---

## 🔭 Next steps / future work

- Train on the **full ~27K-row** Bitext dataset instead of the 2,000-sample subset
- Add automatic evaluation (ROUGE/BLEU vs. held-out responses, or an LLM-as-judge rubric)
- Post-process placeholder tokens (`{{Tracking Number}}`, etc.) into realistic filled values for demo purposes
- Merge the LoRA adapter into the base model (`model.merge_and_unload()`) and quantize to GGUF for local/edge deployment
- Add basic guardrails (PII redaction, refusal handling) appropriate for a real support bot

---

## 📄 License

MIT — see [`LICENSE`](LICENSE). Base model and dataset each carry their own
separate licenses (Llama 3.2 Community License, Bitext dataset license) —
check their respective Hugging Face pages before commercial use.
