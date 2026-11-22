"""B05 extension of the exact ARCTIC grab registry: V2D clip 401 only.

The B06 registry stays at 17 rows and 15 eligible IDs unless PRB_ARCTIC_REGISTRY_B05=1
is set in the process environment. The row pins the same two byte identities as
every B06 row: the exact native source Parquet and the unchanged checker config.

Clip 401's native replay receipt predates the identity fields, as 406's does. Fields
that are present must still match; object name, source hash, URDF hashes and asset
hashes stay enforced. Eligibility is not physical readiness.
"""
from __future__ import annotations

ENV_FLAG = 'PRB_ARCTIC_REGISTRY_B05'
USE_ENV_FLAG = 'PRB_ARCTIC_USE_B05'
ROWS = (
 (401,'s01/box_grab_01','f3beccff2b0460a223c56c1ac3776bc51ec8563fb772c6ea954cfac04f57e37d','0c186ee92aa5d870cfb648b16f5e6322fe8b2c893ec7ae0bc60580b0c98bf41b'),
)
LEGACY_RECEIPT_IDS = (401,)
# Clips 402 and 403 run only behind PRB_ARCTIC_USE_B05=1. The fourth value pins the frozen
# authored subaction contract, not an original checker config; no original config exists.
USE_ROWS = (
 (402,'s01/box_use_01','4b5ed5cacaef83d6ed3e3b9efc21f35303d957fdcbb2442522e5d2b928234c1c','95d5e5f6edf70ec061f8569626385e381980d537a1de2cf2f15c0c67d704d0dd'),
 (403,'s01/capsulemachine_use_01','f4bb201a1b1190c256a19e523dc5cdcf5befc258114fa352b5b93553b9ffd681','00eedc1d17c3c97cc70c5f33dabe4b959540e3802dfb0dc6aec62f131aab0266'),
)
USE_LEGACY_RECEIPT_IDS = (402,403)
USE_CONFIG_DIR = 'success_check/configs/b05_authored_use/'


def enabled(environ):
    return environ.get(ENV_FLAG) == '1'
