release: python -m spacy download pt_core_news_sm
web: gunicorn -k uvicorn.workers.UvicornWorker RecoV4:app --workers 2 --timeout 120 --log-file -
