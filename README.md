# Occlusion Lab

A reconstruction of *Evaluating the Faithfulness of Occlusion-Based Explanations in Face Forgery Detection Across Unseen Generators* from the supplied report and paper. All inputs are synthetic 64 × 64 drawings. No real photographs or generative models are involved.

## Start here

Open **Occlusion Lab.html** directly in a desktop browser. It works offline. It includes 216 precomputed cases covering all training and test families, both fills and three budgets for four drawings per test family in split 0. The results tab includes the full ten-split study and the paper's main tables separately.

For live calculations on all 90 held-out drawings per split, run **Start Lab.cmd** on Windows with Python 3.14 installed. On first use it installs the pinned packages into a local virtual environment. Open http://localhost:8080/ when the server starts. Close the terminal to stop it.

## Three-minute presentation

1. Start with Ring trained and tested on Ring, sample 01, mean colour, 25%. The model correctly detects the seam. Point to a heatmap tile to see its rank and confidence drop. The colours show rank within this image. Even very small differences receive different colours.
2. Compare Keep only with Erase. All displayed probabilities follow the initial predicted class, even when the masked prediction flips. Half the difference gives F. The first example scores close to +0.5. Compare with the random baseline and switch to black fill.
3. Open Transfer results and select Local · mean · 25%. Ring → Checker and Blur → Checker both score 50% accuracy. Their mean F values are 0.0002 and 0.1888. The two detectors lose the same accuracy but retain different amounts of explanation faithfulness.
4. Select Paper · mean · 25% for the original values of 0.008 and 0.498. Explain why this reconstruction supports the equal-accuracy comparison but does **not** establish high faithfulness on missed checker forgeries. For Blur → Checker in local seed 0, mean F is 0.4244 for unaltered examples and below 0.0001 for altered examples. A family average can hide class differences.
5. Switch budgets and fills to check sensitivity. Download the CSV to review all 90 source, target and split combinations for the selected setting.

## Reproduce from source

Run these commands in PowerShell from the extracted project folder. Skip the first two if the environment is already installed.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe evaluate.py --sensitivity
    .\.venv\Scripts\python.exe -m unittest -v
    .\.venv\Scripts\python.exe offline.py
    .\.venv\Scripts\python.exe app.py

The default evaluate.py run only refreshes mean-25. The sensitivity flag regenerates all six settings and overwrites their corresponding files in results. Each CSV provides split-level values. Each JSON provides means and sample standard deviations. The offline build requires all six. The tests check the protocol, complementary masks, probability calculations, summary statistics, API and agreement between the batched and interactive paths.

## Implementation and limits

- study.py constructs three balanced families. Reconstructed choices include RNG seed 42, eye and mouth geometry, RGB palette, noise SD 0.034, random translations, a hard bright ring, a signed checker pattern and red/blue shifts. RGB values are clipped and rounded to bytes. The supplied text did not fully specify the original generator or provide original source code.
- OpenCV HOG uses 9 orientation bins, 8 px cells and 16 px blocks with an 8 px stride. The 16 spectral bins average log(1 + power) across equal radial intervals. Colour features are RGB means followed by population standard deviations. Training-only scaling precedes L2 logistic regression with alpha 10, equivalent to C = 0.1 in the pinned scikit-learn release.
- evaluate.py uses the same stratified indices across families to protect shared unaltered examples. Each seed trains three models, each tested on three 90-image sets. There are 8,100 model-image observations per setting with repeated drawings across seeds. The five random permutations are deterministic per image, family and seed. The ranked budgets use 6, 16 and 26 patches. Every fill gets a fresh ranking.
- The probability difference formula bounds F between −0.5 and +0.5. The wider interval printed in the paper is not the tight bound. CGFD and FADI are computed before averaging across seeds. The app's Methodology tab lists the equations.
- Local within-family accuracy was 100% in all three families. Blur → Ring reached 93.67% against the paper's 100%. The other five transfers reached 50%. The original figures are a reference only. Never present the reconstructed run as an exact replication or use this model to authenticate real images.
- Sample JSON contains zero-based family IDs in Ring, Blur, Checker order, family names, the test slot, dataset index, probabilities, 64 signed scores, selected zero-based patch indices and PNG data URLs for original, keep and erase. The UI displays one-based sample and patch numbers.
