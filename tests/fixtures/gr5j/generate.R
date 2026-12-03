# Independent reference only. Run from this directory with airGR 1.7.9 installed.
if (!requireNamespace("airGR", quietly = TRUE) ||
    as.character(utils::packageVersion("airGR")) != "1.7.9") {
  stop("Install exactly airGR 1.7.9 before generating the reference.")
}
suppressPackageStartupMessages(library(airGR))
forcing <- read.csv("forcing.csv", colClasses = c("character","numeric","numeric"))
dates <- as.POSIXct(forcing$date, format = "%Y-%m-%d", tz = "UTC")
stopifnot(length(dates) == 64L, all(diff(as.numeric(dates)) == 86400),
          all(forcing$precip_mm_day >= 0), all(forcing$pet_mm_day >= 0))
model <- airGR::RunModel_GR5J
inputs <- airGR::CreateInputsModel(model, DatesR = dates,
  Precip = forcing$precip_mm_day, PotEvap = forcing$pet_mm_day)
answers <- list()
for (name in c("exchange_gain_and_loss", "exchange_off")) {
  params <- c(X1=245.918, X2=if (name == "exchange_off") 0 else 1.027,
              X3=90.017, X4=2.198, X5=0.60)
  states <- airGR::CreateIniStates(model, inputs,
    ProdStore=0.3*params[["X1"]], RoutStore=0.5*params[["X3"]], UH2=rep(0, 40))
  options <- airGR::CreateRunOptions(model, inputs,
    IndPeriod_WarmUp=0L, IndPeriod_Run=seq_along(dates), IniStates=states)
  run <- model(inputs, options, params)
  fields <- c("Qsim", "Prod", "Rout", "Exch", "AExch")
  stopifnot(all(vapply(run[fields], function(x) length(x) == length(dates) &&
                       all(is.finite(x)), logical(1))),
            identical(format(run$DatesR, "%Y-%m-%d", tz="UTC"), forcing$date),
            all(run$Qsim >= 0))
  if (name == "exchange_off") stopifnot(all(run$AExch == 0))
  if (name == "exchange_gain_and_loss") stopifnot(any(run$Exch > 0), any(run$Exch < 0))
  answers[[name]] <- data.frame(case=name, forcing, as.list(params),
    Qsim_mm_day=run$Qsim, Prod_mm=run$Prod, Rout_mm=run$Rout,
    Exch_mm_day=run$Exch, AExch_mm_day=run$AExch)
}
output <- do.call(rbind, answers)
stopifnot(nrow(output) == 128L)
write.table(output, "airgr-gr5j-1.7.9.csv", sep=",", quote=FALSE, row.names=FALSE)
