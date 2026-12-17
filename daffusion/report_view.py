import secrets
from wsgiref.simple_server import make_server

import pandas as pd
from django.conf import settings
from django.core.wsgi import get_wsgi_application
from django.http import HttpResponse
from django.urls import path
from django.views.decorators.http import require_safe

from .plots import report_png


@require_safe
def image(request):
    response = HttpResponse(settings.REPORT_IMAGE, content_type="image/png")
    response["Cache-Control"] = "no-store"
    return response


urlpatterns = [path("", image)]


def application(scores):
    settings.configure(
        SECRET_KEY=secrets.token_urlsafe(48),
        DEBUG=False,
        ALLOWED_HOSTS=["localhost", "127.0.0.1"],
        ROOT_URLCONF=__name__,
        REPORT_IMAGE=report_png(scores),
    )
    return get_wsgi_application()


def serve(csv, port=8000):
    app = application(pd.read_csv(csv, keep_default_na=False))
    with make_server("127.0.0.1", port, app) as server:
        server.serve_forever()
