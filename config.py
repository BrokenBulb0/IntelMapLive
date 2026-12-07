from typing import List, Tuple, Union
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configuración del mapa
MAP_CENTER: Tuple[float, float] = (0.00, 0.00)
DEFAULT_ZOOM: int = 1
MAX_ENTRIES: int = 500

# Canales de Telegram a monitorear
CHANNELS: List[Union[str, int]] = [
    int(value) if value.lstrip("-").isdigit() else value
    for value in (part.strip() for part in os.getenv("INTELMAP_LEGACY_CHANNELS", "").split(","))
    if value
]

# Grupo de monitorización
_monitor = os.getenv("INTELMAP_LEGACY_GROUP", "").strip()
MONITOR_GROUP = int(_monitor) if _monitor.lstrip("-").isdigit() else _monitor or None

# Optional lookups for the original local dashboard.
COUNTRY_CENTROIDS = {}
COUNTRY_ALIASES = {}

# Configuración de directorios
MEDIA_DIR = os.path.join(BASE_DIR, 'media')
DB_PATH = os.path.join(BASE_DIR, 'intel_data.db')
LOG_DIR = os.path.join(BASE_DIR, 'logs')

# Crear directorios necesarios
os.makedirs(MEDIA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
