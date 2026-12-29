# CSCD 613 — Healthcare and Agriculture

Start here. Open your dataset folder and check the next task. The table shows the starting status. Use GitHub Issues for live updates.

| Folder | Problem | Owner | Reviewer | Initial status |
|---|---|---|---|---|
| [D1](D1/) | FAOSTAT crop yield | Member 1 | Member 2 | Confirm progress |
| [D2](D2/) | MEPS expenditure bands | Member 2 | Member 3 | Confirm progress |
| [D3](D3/) | Diabetes readmission | Member 3 | Member 4 | Stage 2 ready for review |
| [D4](D4/) | Winnipeg crop mapping | Member 4 | Member 5 | Stage 2 review requested |
| [D5](D5/) | HCDD chronic disease labels | Member 5 | Member 1 | Confirm progress |

## How we work

1. The coordinator opens five issues using the links below, one per folder. Assign each issue to its owner and tag the reviewer.
2. Before working in Colab, open the latest notebook from GitHub. Only the owner edits that notebook. Use a branch such as d3/stage-2 and save the notebook back to the same path on that branch. Alternatively download the notebook and upload it to the branch in GitHub.
3. Open a pull request and link the issue. The reviewer runs the notebook from the top, checks the evidence and comments. Merge after review. Start the next session from the merged copy.
4. Post progress in the issue using Done / Next / Blocked. Close after review. Open a new issue for the next stage.

Do not commit patient rows, raw data, credentials, signed forms or confidential peer assessments. Inspect notebook outputs before upload. Browser uploads do not enforce .gitignore. Keep only aggregate results. Use the report and slides folders for shared drafts.

## Open a tracking issue

- [Create D1 review issue](https://github.com/skadjei/CSCD613-Mini-Capstone/issues/new?title=D1+%E2%80%94+Stage+2+review&body=Confirm+eight+usable+predictors+and+remove+yield+leakage.%0A%0A-+%5B+%5D+Add+notebook+and+run+instructions%0A-+%5B+%5D+Share+aggregate+results%0A-+%5B+%5D+Reviewer+checks+for+leakage+and+reruns+notebook%0A%0ADone%3A%0ANext%3A%0ABlocked%3A)
- [Create D2 review issue](https://github.com/skadjei/CSCD613-Mini-Capstone/issues/new?title=D2+%E2%80%94+Stage+2+review&body=Compare+two+training-only+binning+schemes+and+retain+the+continuous+target.%0A%0A-+%5B+%5D+Add+notebook+and+run+instructions%0A-+%5B+%5D+Share+aggregate+results%0A-+%5B+%5D+Reviewer+checks+for+leakage+and+reruns+notebook%0A%0ADone%3A%0ANext%3A%0ABlocked%3A)
- [Create D3 review issue](https://github.com/skadjei/CSCD613-Mini-Capstone/issues/new?title=D3+%E2%80%94+Stage+2+review&body=Review+patient+separation%2C+balancing+and+feature+stability.%0A%0A-+%5B+%5D+Add+notebook+and+run+instructions%0A-+%5B+%5D+Share+aggregate+results%0A-+%5B+%5D+Reviewer+checks+for+leakage+and+reruns+notebook%0A%0ADone%3A%0ANext%3A%0ABlocked%3A)
- [Create D4 review issue](https://github.com/skadjei/CSCD613-Mini-Capstone/issues/new?title=D4+%E2%80%94+Stage+2+review&body=Preserve+all+174+predictors+and+refit+selection+in+every+fold.%0A%0A-+%5B+%5D+Add+notebook+and+run+instructions%0A-+%5B+%5D+Share+aggregate+results%0A-+%5B+%5D+Reviewer+checks+for+leakage+and+reruns+notebook%0A%0ADone%3A%0ANext%3A%0ABlocked%3A)
- [Create D5 review issue](https://github.com/skadjei/CSCD613-Mini-Capstone/issues/new?title=D5+%E2%80%94+Stage+2+review&body=Verify+six+labels%2C+missing+label+handling+and+iterative+stratification.%0A%0A-+%5B+%5D+Add+notebook+and+run+instructions%0A-+%5B+%5D+Share+aggregate+results%0A-+%5B+%5D+Reviewer+checks+for+leakage+and+reruns+notebook%0A%0ADone%3A%0ANext%3A%0ABlocked%3A)

## Colab

[Open D3 in Colab](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D3/D3_Stage2.ipynb) after authorising private repository access. If access is unavailable, download the notebook and upload it to Colab.
