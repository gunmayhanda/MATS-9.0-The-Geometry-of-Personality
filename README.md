# Personality Activation Steering

A toolkit for controlling personality traits in language models through activation steering. This repository contains code for extracting, validating, and manipulating personality vectors in Gemma-2-2B-IT using the Big Five personality framework.

## What This Does

- **Extracts personality vectors** from model activations using contrastive datasets
- **Steers model behavior** by modifying internal activations during generation
- **Validates steering effectiveness** using LLM-as-a-judge evaluation
- **Tests adversarial robustness** against contradictory instructions
- **Enables vector composition** for blended personality traits

## Files

- `personality_dataset_generation.py` - Generates contrastive personality datasets
- `activation_vector_extraction.ipynb` - Extracts personality vectors from model activations
- `activation_vector_validation.ipynb` - Validates and purifies personality vectors
- `activation_vector_arithmetic.ipynb` - Tests adversarial robustness and vector composition
- `activation_llm_as_judge_val.ipynb` - LLM-as-a-judge validation pipeline

## Quick Start

### 1. Install Dependencies

```bash
pip install torch transformers transformer-lens scikit-learn pandas numpy matplotlib seaborn openai
```

### 2. Generate Dataset

```bash
python personality_dataset_generation.py --dataset_name holistic-ai/personality_manipulation --output_dir . --api_delay 0.5
```

### 3. Run Analysis Pipeline

Execute the notebooks in order:
1. `activation_vector_extraction.ipynb` - Extract vectors
2. `activation_vector_validation.ipynb` - Validate and purify
3. `activation_vector_arithmetic.ipynb` - Test robustness
4. `activation_llm_as_judge_val.ipynb` - Final validation

## Configuration

- **Model**: Gemma-2-2B-IT (2.2B parameters, 26 layers)
- **Target Layer**: 15 (post-attention layer normalization)
- **Steering Strength**: 150.0 (universal)
- **Device**: CUDA (when available)

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- Azure OpenAI API access (for dataset generation)

## Environment Setup

1. Create virtual environment:
```bash
python -m venv personality_env
source personality_env/bin/activate  # On Windows: personality_env\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
# Create .env file
echo "AZURE_OPENAI_SUBSCRIPTION_KEY=your_key" >> .env
echo "AZURE_OPENAI_ENDPOINT=your_endpoint" >> .env
echo "AZURE_OPENAI_API_VERSION=2024-02-15-preview" >> .env
echo "AZURE_OPENAI_DEPLOYMENT=your_deployment" >> .env
echo "HF_TOKEN=your_hf_token" >> .env
```

## Troubleshooting

**CUDA out of memory**: Reduce batch size in notebook configurations
**API rate limits**: Increase `--api_delay` parameter in dataset generation
**Model loading issues**: Ensure sufficient disk space for model cache (~5GB)

## License

This project is for research purposes. Please cite appropriately if used in academic work.
