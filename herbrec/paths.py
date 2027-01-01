"""项目路径集中定义，避免源码移动后默认数据路径变化。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DATA = ROOT / 'data' / 'external'
RAW_EXTERNAL = EXTERNAL_DATA / 'raw'
