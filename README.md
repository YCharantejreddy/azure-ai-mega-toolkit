# Azure AI toolkit

A Flask application for working with text, PDFs, audio and images. Start with one short passage and compare extractive summaries, sentiment analysis and translation before trying file uploads.

## How requests are handled

~~~mermaid
flowchart LR
  A[Browser] --> B[Flask routes]
  B --> C[Text and PDF processing]
  B --> D[Audio and image processing]
  C --> E[Azure Language or Translator]
  D --> F[Azure Speech or Vision]
~~~

[Application code](./app.py) · [Templates](./templates/) · [Dependencies](./requirements.txt) · [Dockerfile](./Dockerfile)

## Local setup

From the repository root in a POSIX shell, create an isolated Python environment.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m flask --app app routes
~~~

Set FLASK_SECRET_KEY to a private random value. Configure your own resources through environment variables. Keep credentials and uploaded files out of Git. Azure requests can incur charges.

| Feature | Configuration variables |
| --- | --- |
| Summaries and sentiment | LANGUAGE_ENDPOINT, LANGUAGE_SUBSCRIPTION_KEY |
| Translation | TRANSLATOR_ENDPOINT, TRANSLATOR_SUBSCRIPTION_KEY, TRANSLATOR_REGION |
| Audio transcription | SPEECH_ENDPOINT, SPEECH_SUBSCRIPTION_KEY, SPEECH_REGION |
| Image analysis | VISION_ENDPOINT, VISION_SUBSCRIPTION_KEY |

Review DATABASE_URL, UPLOAD_FOLDER_NAME and NLTK_DATA for your local environment. Account features require a configured database and initialized tables.

Run `python -m flask --app app run` and open the printed local address. Check the home page first, then try the toolkit with synthetic text. Verify that an extractive summary contains sentences from the input. If a feature fails, check that its endpoint, region and key belong to the same resource.
