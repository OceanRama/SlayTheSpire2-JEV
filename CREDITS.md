# Built on SpireNet

See [third-party notices](THIRD_PARTY.md) for the Open-Jev prompt format and the SpireAdvisor frame interface used by the [decision harness](HARNESS.md).

**Without [YuuLuo's SpireNet](https://github.com/YuuLuo/spirenet), we would not have achieved this clear.** Its reinforcement learning, headless infrastructure and trained Ironclad policy supplied the environment and supervision that made this experiment feasible. Please credit SpireNet directly when discussing this work.

| Component | What we used |
| --- | --- |
| [SpireNet](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13) | Headless host, observation and legal-action interfaces, policy loading, public history and cycle controls. [Upstream MIT license](https://github.com/YuuLuo/spirenet/blob/main/LICENSE). |
| [SpireNet S49](https://github.com/YuuLuo/spirenet/releases/tag/v2.1) | Frozen Ironclad teacher, `IRONCLAD-S49-v41954-ema.pt`, SHA-256 `7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686`. The teacher weights are not redistributed. |
| [SpireAdvisor](https://github.com/YuuLuo/spire-advisor/tree/66b1322b3075e1e424f16dd48362c735d384dc7e) | YuuLuo's client integration and observation protocol underpin the local tooling. [MIT](https://github.com/YuuLuo/spire-advisor/blob/66b1322b3075e1e424f16dd48362c735d384dc7e/LICENSE). |
| [Open-Jev](https://github.com/Zefan-Cai/Open-Jev) | Open implementation of joint candidate evaluation. We used its candidate and scoring approach. This is an independent experiment, unaffiliated with TypeSafe or the upstream authors. [MIT](https://github.com/Zefan-Cai/Open-Jev/blob/main/LICENSE). |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Qwen text backbone from revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. No model files included. |
| [Slay the Spire 2](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/) | Game and footage content belong to Mega Crit and their respective owners. [Content policy](https://megacrit.com/content-policy/). Unofficial research demo. |

Our contribution is the public-state representation, action grouping, training curriculum, local 9B adaptation, evaluation and replay audit. The public code is a standalone reference for the core computations. The upstream licenses remain independent of the noncommercial terms on our contributions.
