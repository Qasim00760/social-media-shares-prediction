# Social Media Shares Prediction

Estimates the chance that a news article will be popular on social media (1,400 shares or more) using only what is known when it is published, for editors deciding which stories to promote. A Gradient Boosting model trained on 39,644 real Mashable articles reaches ROC AUC 0.736 on newer articles it never saw; of the articles it ranks in the top fifth, 76% were popular, against 19% in the bottom fifth.

## Live Demo

https://mq-social-media-shares-prediction.streamlit.app/

## Tech Stack

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Jupyter Notebook

## Getting Started

```bash
git clone https://github.com/Qasim00760/social-media-shares-prediction.git
cd social-media-shares-prediction
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501 and trains the model on first load from `data/online_news_popularity.csv.gz`. The full analysis and model comparison are in `notebooks/social_media_shares_prediction.ipynb`.

The model is trained on the oldest 80% of articles and tested on the newest 20%, so it is judged on the future as it would be in use. The first version used a social media post dataset whose engagement rate was calculated from its own inputs and whose counts were random; it was replaced with this real data.

Data source: [Online News Popularity](https://archive.ics.uci.edu/dataset/332/online+news+popularity), UCI Machine Learning Repository (Fernandes, Vinagre, Cortez and Sernadela, 2015).

## Environment Variables

None. The project does not use API keys or secrets. `.env.example` is included and explains this.

## Screenshots

![Streamlit app scoring the chance of an article reaching 1,400 shares](docs/screenshots/app.png)

## Project Structure

```
app.py          Streamlit app
src/            loading, cleaning, time based split, model and charts
notebooks/      full analysis and model comparison
data/           UCI dataset (compressed CSV)
reports/        exported tables and charts
```
