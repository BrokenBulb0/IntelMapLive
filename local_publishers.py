"""First-party Spanish-language headlines. Locations describe the publisher's jurisdiction.

RSS checked 13 December 2026. The feeds suggest hourly polling where indicated
and publish at different rates. Retain the source name, date and original title.
The policy references below apply to the headline index, not to full articles or media.
"""

from urllib.parse import urlsplit

from national import COUNTRIES


def _publisher(code, identifier, name, url, feed, topic, role, license_label, terms, *, kind="official"):
    country = COUNTRIES[code]
    return {
        "id": identifier, "name": name, "url": url, "feed": feed,
        "hosts": (urlsplit(url).hostname,), "jurisdiction": code, "label": country["name"],
        "region": country["region"], "latitude": country["latitude"], "longitude": country["longitude"],
        "language": "es", "kind": kind, "topic": topic, "role": role, "license": license_label, "terms": terms,
    }


LOCAL_PUBLISHERS = (
    _publisher(
        "EC", "inec-ec", "Instituto Nacional de Estadística y Censos (INEC)",
        "https://www.ecuadorencifras.gob.ec/",
        "https://www.ecuadorencifras.gob.ec/category/sala-de-prensa/noticias/feed/",
        "Economy", "National statistics office press releases",
        "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/",
    ),
    _publisher(
        "PE", "gob-pe", "Gob.pe",
        "https://www.gob.pe/", "https://www.gob.pe/busquedas.rss?contenido%5B%5D=noticias&sort_by=recent",
        "Policy", "Public announcements from Peruvian government agencies",
        "News attribution · Legislative Decree 822, article 9(c)",
        "https://www.gob.pe/institucion/pcm/normas-legales/1670023-822",
    ),
    _publisher(
        "CO", "cinep-co", "Cinep/Programa por la Paz",
        "https://cinep.org.co/", "https://cinep.org.co/feed/",
        "Society", "Periodic publications by a Colombian peace research institute",
        "Reused with attribution to Cinep/Programa por la Paz", "https://cinep.org.co/", kind="publisher",
    ),
    _publisher(
        "CL", "economia-cl", "Ministerio de Economía, Fomento y Turismo",
        "https://www.economia.gob.cl/", "https://www.economia.gob.cl/feed",
        "Economy", "National ministry announcements on economic policy and investment",
        "Public web information · Decree 14, section 3(e)",
        "https://www.bcn.cl/leychile/navegar?idNorma=1059778",
    ),
    _publisher(
        "AR", "nexciencia-ar", "NEXciencia · Universidad de Buenos Aires",
        "https://nexciencia.exactas.uba.ar/", "https://nexciencia.exactas.uba.ar/feed/",
        "Science", "Research news from a public university",
        "CC BY 3.0", "https://creativecommons.org/licenses/by/3.0/",
    ),
    _publisher(
        "MX", "ine-mx", "Instituto Nacional Electoral · Central Electoral",
        "https://centralelectoral.ine.mx/", "https://centralelectoral.ine.mx/feed/",
        "Policy", "National election authority announcements",
        "Individual titles · Federal Copyright Law, article 14(V)",
        "https://www.diputados.gob.mx/LeyesBiblio/pdf/LFDA.pdf",
    ),
)
