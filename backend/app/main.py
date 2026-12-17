import os

import uvicorn
from fastapi import FastAPI

import shared.config  # noqa: F401  (loads the env file before other imports read it)
from app.webhooks import webhook_router

app = FastAPI()
app.include_router(webhook_router)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
