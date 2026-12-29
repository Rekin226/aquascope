# Burkina Faso: hydrological data access survey

Source survey for [#446](https://github.com/Rekin226/aquascope/issues/446). Reviewed 2026-12-29.

## Agency and products

The Direction générale des ressources en eau et de l’hydraulique (DGREH) publishes hydrological information for Burkina Faso. Its [hydrological yearbook page](https://dgre.gov.bf/note-de-suivi-de-la-qualite-des-eaux/annuaire-hydrologique/) describes analyses of representative gauges by basin, based on the national water information system (SNIEau). The [agency homepage](https://dgre.gov.bf/) also lists monthly bulletins and ten-day hydrological notes.

An [archived national yearbook](https://dgre.gov.bf/documents/5/Annuaire_hydrologique_national_20091.pdf) describes the gauge network and indicates that additional station data can be obtained by contacting the agency. Availability in a report does not establish availability as a downloadable time series.

## Access and reuse

| Item | Finding |
| --- | --- |
| Variables | The request form lists discharge (débit), water level (cote), piezometric level and other parameters. |
| Access | Public report pages and PDF publications; the [data request form](https://dgre.gov.bf/demande-de-donnees/) offers access by request. |
| Registration | The form asks for name, email, organization, date range and intended use. No account requirement was observed for reading the form. |
| Machine-readable series | No documented public time-series API or bulk CSV download was verified in this review. |
| Redistribution | No explicit permission to redistribute station series was found in the pages reviewed. Confirm the applicable terms with DGREH before mirroring data. |

## Follow-up

Ask the agency whether it can supply a documented CSV or API with station identifiers, coordinates, units, timestamps and quality flags, and whether redistribution is permitted. If access is granted, compare a sample with the published yearbook before proposing a collector. No data request was submitted as part of this survey.

## Résumé en français

La DGREH publie des bulletins et annuaires hydrologiques. Son formulaire permet de demander notamment des débits et des cotes. La présence d’une API publique documentée et les droits de redistribution restent à confirmer auprès de l’agence.
