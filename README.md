# Hakob Petrosyan

**Machine Learning Engineer | LLM training, RL post-training, and inference optimization**

[Résumé](https://github.com/hakob-petro/hakob-petro/blob/master/HPResume.pdf) · [LinkedIn](https://www.linkedin.com/in/jacpetro/) · [Email](mailto:jacpetrosyan@gmail.com) · [Telegram](https://t.me/jacpetro)

I work on the LLM training and inference stack: distributed training, parameter-efficient fine-tuning, RL post-training, and faster inference. I'm currently a Member of Technical Staff at [OpenRefinery](https://openrefinery.ai/), where I evaluate datasets, benchmarks, and RL environments used to train AI models.

I hold an MSc in Applied Mathematics and Computer Science from the Moscow Institute of Physics and Technology (MIPT), and I'm a winner of Armenia's national olympiads in mathematics, physics, and astronomy.

## Selected work

- **RL environments:** Designed and shipped training environments for agentic ML engineering tasks, covering task design, grading rubrics, verification logic, and defenses against reward hacking.
- **Distributed training:** Parallelized LLM training with tensor, pipeline, and data parallelism using Megatron-LM, DeepSpeed, and FSDP, on clusters of up to 5 nodes with 8×H100 each.
- **Post-training:** Fine-tuned open-source LLMs with LoRA and QLoRA across SFT, DPO, ORPO, and GRPO, including reasoning models for medical and chemistry tasks.
- **Inference:** Raised the throughput of an internal inference engine by 1.7× to 3.5× with speculative decoding (EAGLE, Medusa, ReDrafter).
- **Benchmarks and data quality:** Reviewed Terminal-Bench-Science tasks with domain experts from Stanford and other institutions, and built infrastructure for parallel experiments and repeatable data checks.

## Technical skills

| Area | Tools |
| :--- | :--- |
| **Languages and frameworks** | Python, PyTorch, JAX, Flax, Optax |
| **Training and post-training** | DeepSpeed, FSDP, Transformers, TRL, PEFT, MS-Swift, Torchtune |
| **Inference** | vLLM, TensorRT, TEI |
| **RL and agents** | Gymnasium, Harbor, PydanticAI, OpenAI API |
| **Systems** | Linux, Docker, MPI, OpenMP, Tailscale/Headscale |

## Personal projects

- [forward-forward](https://github.com/hakob-petro/forward-forward): Hinton's forward-forward training algorithm in PyTorch
- [ProjectedGradientDescent](https://github.com/hakob-petro/ProjectedGradientDescent): a custom PyTorch optimizer for projected gradient descent
- [Parallel-Programming](https://github.com/hakob-petro/Parallel-Programming): MPI and pthreads programs, including a finite-difference PDE solver
- [SpinLocks](https://github.com/hakob-petro/SpinLocks): TTAS and ticket lock implementations in C++
