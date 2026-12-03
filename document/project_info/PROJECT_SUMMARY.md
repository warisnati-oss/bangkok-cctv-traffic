# Bangkok CCTV Image Analysis: Project Summary

**Course:** 2110531 Data Science and Data Engineering Tools (Grad), semester 2026/1
**Weight:** 15% of the course grade

## Key Dates

| Date | What |
|---|---|
| Sat 10 Oct 2026 | Project released |
| **Sat 31 Oct 2026** | Create the student group in myCourseVille (MCV) |
| **Sun 6 Dec 2026** | Submit the package via MCV (late submissions lose points) |

## Objective

Build a practical workflow that:
1. Turns **raw Bangkok CCTV images** into **structured data**.
2. Analyzes meaningful **spatial and/or temporal patterns**.
3. Presents the insights in an **analytical (BI) dashboard**.

## Dataset

- Traffic camera images scraped from the **Bangkok Metropolitan Administration (BMA) Traffic** platform.
- **100 CCTV camera locations**, with about **604–631 images per camera** (roughly 60k images in total).
- Conditions are uncontrolled: camera angles, road layouts, traffic density and backgrounds all differ.
- Image quality depends on time of day and lighting: low light, glare, shadows, and reflections from wet roads.
- Raw images: https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni?usp=sharing
- The PDF includes a map of the 100 camera locations.

## Team

- Up to **3 members** per group.

## Required Components (minimum 4)

The project should show an end-to-end data science workflow. Full automation is optional.

1. **Data Engineering**: data cleansing and preparation. Workflow management (an orchestrated end-to-end pipeline) is a plus. *Web scraping does **not** count here.*
2. **Data Science**: analytical methods to explore patterns, trends and insights.
3. **BI Dashboard**.
4. **Insights**: the outcome of the analysis.

Bonus points for: a high-quality processing workflow, extra components, and deeper analysis.

## Required Task: Extra Data via Web Scraping

This is separate from the Data Engineering component. Pick one option:
- **Simple scraping / APIs:** at least **3 additional data sources**, or
- **Interactive websites** (Playwright, Selenium, Crawlee, etc.): **1 additional source** is enough.

Integrating several relevant sources may earn extra points.

## Constraints (FAQ)

- **The model trained for the take-home midterm cannot be reused.** A new model must be trained for this project.

## Scoring (15%)

### Part 1: Implementation (10%)
- **Completeness:** all 4 components plus web scraping.
- **Interestingness:** effort (e.g., additional data), execution, technical quality, and other factors.

### Part 2: Submission Package (5%)
- **Presentation video (15 min)** on YouTube, unlisted or public. Presentation quality is a key factor. It must cover:
  1. The data used, including the additional sources.
  2. A breakdown of each component, with a **diagram of how they connect**, plus the analysis results.
  3. A **demo** of interesting results.
- **Other deliverables:** source code and presentation slides (PDF).
- Submit a **Google Drive folder link** on MCV, with "Anyone with the link: viewer" access.

## Submission Checklist

- [x] Group created in MCV (by 31 Oct 2026)
- [ ] Data engineering pipeline (cleaning and prep, ideally orchestrated)
- [ ] Newly trained model / analysis (not the midterm model)
- [ ] Web scraping: 3 or more simple sources, or 1 or more interactive sources
- [ ] BI dashboard
- [ ] Insights documented
- [ ] 15-min YouTube video (unlisted/public) with architecture diagram and demo
- [ ] Slides (PDF) and source code in a public-viewer Google Drive folder
- [ ] Drive link submitted on MCV by 6 Dec 2026
- [ ] Video posted in Discord **#project-showroom** with a short description
- [ ] Double-check that the YouTube and Drive links open (**an inaccessible link means a score of 0**)
