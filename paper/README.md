# Overleaf LaTeX Paper (Step 8)

Publication-ready IEEEtran manuscript grounded strictly in the repository's verified metrics (`backend/data/metrics.json`, `backend/model_metadata.json`, `backend/survival_metadata.json`, and `backend/tests/test_php_api.php`).

## Files

| File | Purpose |
| :--- | :--- |
| `main.tex` | Full IEEE journal-format manuscript with 8 tables and 3 vector TikZ/PGFPlots figures (zero missing external image files) |
| `references.bib` | BibTeX citations (Antonio et al. 2019, Duong & Phan 2026, TabNet, XGBoost, LightGBM, CatBoost, Antolini $C_{\mathrm{td}}$, IPCW IBS, IPA, etc.) |

## How to Compile on Overleaf (2 Minutes)

1. Go to https://www.overleaf.com → **New Project** → **Blank Project**.
2. Upload both `paper/main.tex` and `paper/references.bib` into the Overleaf project root (replace the default `main.tex`).
3. Before submitting, search `main.tex` and update these placeholders:
   - `[University Name]` and `[author@university.edu]` (author block)
   - `Author~Placeholder~1` / `Author~Placeholder~2` (team names/roles)
   - `[AWS-EC2-PUBLIC-IP]` (your live EC2 public IP once deployed)
   - *(Optional)* Add screenshots of your live dashboard (`http://<EC2-IP>:4200`), GitHub Actions green runs, and Ansible `changed=0` second run as extra figures.
4. Click **Recompile** (pdfLaTeX — default on Overleaf).
5. Click **Download PDF**, save it as `paper/hotel_cancellation_paper.pdf`, and commit it to GitHub:
   ```bash
   git add paper/hotel_cancellation_paper.pdf paper/main.tex
   git commit -m "docs(paper): add compiled Overleaf PDF and final author/EC2 details"
   git push origin main
   ```
