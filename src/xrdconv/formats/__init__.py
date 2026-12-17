"""One module per file format. Importing this package registers them all."""

from . import (  # noqa: F401
    bruker_brml,
    bruker_raw,
    bruker_uxd,
    excel_xlsx,
    fit2d_chi,
    gsas,
    jade_mdi,
    nexus,
    panalytical_xrdml,
    pdcif,
    philips_rd,
    philips_udf,
    psi_dmc,
    rietveld_text,
    rigaku_asc,
    rigaku_ras,
    shimadzu_raw,
    sietronics_cpi,
    xpowder_plv,
    xy,
)
