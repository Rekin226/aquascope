"""Data collectors for Taiwan and global water data sources."""

from aquascope.collectors.aquastat import AquastatCollector
from aquascope.collectors.argentina_ina import ArgentinaINACollector
from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.collectors.bom import BOMCollector
from aquascope.collectors.brazil_ana import BrazilANACollector
from aquascope.collectors.brazil_ana_rnqa import BrazilANARNQACollector
from aquascope.collectors.camels_br import CAMELSBRCollector
from aquascope.collectors.camels_cl import CAMELSCLCollector
from aquascope.collectors.canada_hydat import CanadaHydatCollector
from aquascope.collectors.colorado_cdss import ColoradoCDSSCollector
from aquascope.collectors.copernicus import CopernicusCollector
from aquascope.collectors.eu_wfd import EUWFDCollector
from aquascope.collectors.france_hubeau import HubeauHydrometrieCollector
from aquascope.collectors.gemstat import GEMStatCollector
from aquascope.collectors.ghana_gmet import GhanaGMetCollector
from aquascope.collectors.grdc import GRDCCollector
from aquascope.collectors.greece_hydroscope import GreeceHydroscopeCollector
from aquascope.collectors.greece_openhi import GreeceOpenhiCollector
from aquascope.collectors.india_wris import IndiaWRISCollector
from aquascope.collectors.ireland_opw import IrelandOPWCollector
from aquascope.collectors.japan_mlit import JapanMLITCollector
from aquascope.collectors.korea_wamis import KoreaWAMISCollector
from aquascope.collectors.noaa_nwps import NOAANWPSCollector
from aquascope.collectors.openmeteo import OpenMeteoCollector
from aquascope.collectors.pegelonline import PegelonlineCollector
from aquascope.collectors.poland_imgw import PolandIMGWCollector
from aquascope.collectors.sdg6 import SDG6Collector
from aquascope.collectors.singapore_nea import SingaporeNEACollector
from aquascope.collectors.south_africa_dws import SouthAfricaDWSCollector
from aquascope.collectors.taiwan_civil_iot import TaiwanCivilIoTCollector
from aquascope.collectors.taiwan_cwa import TaiwanCWACollector
from aquascope.collectors.taiwan_datagov import TaiwanDataGovCollector
from aquascope.collectors.taiwan_moenv import TaiwanMOENVCollector
from aquascope.collectors.taiwan_wra import (
    TaiwanWRAGroundwaterCollector,
    TaiwanWRAGroundwaterDailyCollector,
    TaiwanWRAReservoirCollector,
    TaiwanWRAWaterLevelCollector,
)
from aquascope.collectors.taiwan_wra_fhy import TaiwanWRAFhyCollector
from aquascope.collectors.taiwan_wra_iot import TaiwanWRAIoTCollector
from aquascope.collectors.uk_ea import UKEACollector
from aquascope.collectors.usgs import USGSCollector
from aquascope.collectors.wapor import WaPORCollector
from aquascope.collectors.wqp import WQPCollector

__all__ = [
    "AquastatCollector",
    "ArgentinaINACollector",
    "BaseCollector",
    "CollectorError",
    "BOMCollector",
    "BrazilANACollector",
    "BrazilANARNQACollector",
    "CAMELSCLCollector",
    "CAMELSBRCollector",
    "CopernicusCollector",
    "EUWFDCollector",
    "GEMStatCollector",
    "GhanaGMetCollector",
    "GRDCCollector",
    "GreeceHydroscopeCollector",
    "GreeceOpenhiCollector",
    "HubeauHydrometrieCollector",
    "IndiaWRISCollector",
    "JapanMLITCollector",
    "KoreaWAMISCollector",
    "NOAANWPSCollector",
    "OpenMeteoCollector",
    "PolandIMGWCollector",
    "PegelonlineCollector",
    "SDG6Collector",
    "SingaporeNEACollector",
    "SouthAfricaDWSCollector",
    "TaiwanCivilIoTCollector",
    "TaiwanDataGovCollector",
    "TaiwanCWACollector",
    "TaiwanMOENVCollector",
    "TaiwanWRAFhyCollector",
    "TaiwanWRAGroundwaterCollector",
    "TaiwanWRAGroundwaterDailyCollector",
    "TaiwanWRAIoTCollector",
    "TaiwanWRAReservoirCollector",
    "TaiwanWRAWaterLevelCollector",
    "UKEACollector",
    "USGSCollector",
    "WaPORCollector",
    "WQPCollector",
    "IrelandOPWCollector",
    "ColoradoCDSSCollector",
    "CanadaHydatCollector",
]
