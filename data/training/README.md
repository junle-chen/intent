# Training and validation inputs

These are source-task pools used to prepare model-specific Teacher targets.
`train.json` supplies training candidates; `validation.json` supplies the
separate validation pool. Teacher admission can retain different subsets for
different models.

| File | Purpose |
|---|---|
| [actions/train.json](actions/train.json) | Actions training candidates. |
| [actions/validation.json](actions/validation.json) | Actions validation candidates. |
| `code/train.json` | Code training candidates; supplied as a separate large asset. |
| [code/train_sample.json](code/train_sample.json) | One unchanged MBPP training task for inspecting the format; not a replacement for the full Code pool. |
| [code/validation.json](code/validation.json) | Code validation candidates. |
| [database/train.json](database/train.json) | Database training candidates before the reviewed corrections and admission. |
| [database/validation.json](database/validation.json) | Database validation candidates processed by the same preparation flow. |
| [database/review.json](database/review.json) | SQL corrections, excluded candidates and input identities applied during Database preparation. |
| [math/train.json](math/train.json) | Math training candidates. |
| [math/validation.json](math/validation.json) | Math validation candidates. |

See [external asset setup](../README.md#external-assets) for Code training data.
The paper's generated Teacher banks are not included in this repository.
The [OPSD launcher](../../scripts/intent_opsd.py) writes generated Teacher banks
to `outputs/admission/`. Matched SFT reuses the paired OPSD run's admitted targets
and saved Student histories to prepare its examples.
