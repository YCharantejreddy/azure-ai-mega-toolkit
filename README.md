# CogniAzure | Azure AI toolkit

A Flask application for working with text, PDFs, audio and images. Start with one short passage and compare extractive summaries, sentiment analysis and translation before trying file uploads.

## Try the summary logic offline

With Python 3.11, run `python -m unittest -v test_summary_contract` from the project root. The seven tests use simulated SDK responses and require no cloud account or third-party dependencies. They check sentence limits, ordering, both summary formats, empty responses and document errors. They do not measure model quality.

### Example request

With the app running locally and Azure Language configured, send a synthetic incident report.

~~~bash
curl http://127.0.0.1:5000/process-text-content \
  --data-urlencode 'inputType=text' \
  --data-urlencode 'actionType=summarize_extractive' \
  --data-urlencode 'sentenceCount=2' \
  --data-urlencode 'textInput=Ticket opened. A worker timed out. The team restarted it. Service restored.'
~~~

An illustrative extractive response is `{"summary":"Ticket opened. Service restored."}`. Azure may select different sentences. Check each sentence against the source. For abstractive summaries, check whether the result preserves the cause, action and outcome.

Change the count to 11 to exercise validation before any Azure request. Expect HTTP 400 and `{"error":"Choose a whole number of sentences from 1 to 10."}`. If Azure returns no usable summary, the app returns an error and skips saving that result to history.

## How requests are handled

~~~mermaid
flowchart LR
  A[Browser] --> B[Flask routes]
  B --> C[Text and PDF processing]
  B --> D[Audio and image processing]
  C --> E[Azure Language or Translator]
  D --> F[Azure Speech or Vision]
  E -->|Language summaries| G[Summary response handling]
  G --> H[JSON response]
  G -->|Successful summary for signed-in user| I[(SQLAlchemy history)]
  I --> J[PDF export]
~~~

[Application code](./app.py) · [Templates](./templates/) · [Dependencies](./requirements.txt) · [Dockerfile](./Dockerfile)

## Local setup

From the repository root in a POSIX shell, create an isolated Python environment.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export FLASK_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m flask --app app routes
~~~

Startup requires FLASK_SECRET_KEY. For deployment, use a stable random value shared by all workers. The command above generates a temporary one for local development. Configure your own resources through environment variables. Keep credentials and uploaded files out of Git. Azure requests can incur charges.

| Feature | Configuration variables |
| --- | --- |
| Summaries and sentiment | LANGUAGE_ENDPOINT, LANGUAGE_SUBSCRIPTION_KEY |
| Translation | TRANSLATOR_ENDPOINT, TRANSLATOR_SUBSCRIPTION_KEY, TRANSLATOR_REGION |
| Audio transcription | SPEECH_ENDPOINT, SPEECH_SUBSCRIPTION_KEY, SPEECH_REGION |
| Image analysis | VISION_ENDPOINT, VISION_SUBSCRIPTION_KEY |

Review DATABASE_URL, UPLOAD_FOLDER_NAME and NLTK_DATA for your local environment. Account features require a configured database and initialized tables.

For local development, run `python app.py` to initialise tables and directories. Keep the development server on a trusted network. Alternatively, after initialisation run `python -m flask --app app run` and open the printed local address. Check the home page first, then try the toolkit with synthetic text. Verify that an extractive summary contains sentences from the input. If a feature fails, check that its endpoint, region and key belong to the same resource.


## Delivery

GitHub Actions checks Python 3.11 compilation, offline tests, dependency installation and Flask route registration. The two App Service workflows run only on manual dispatch from main. Verify the target subscription, workload identity, app settings and database before choosing one. A passing build does not prove Azure access.
