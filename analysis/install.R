options(repos = c(CRAN = "https://cloud.r-project.org"))
for (package in c("BiocManager", "remotes")) {
    if (!requireNamespace(package, quietly = TRUE)) install.packages(package)
}
BiocManager::install(c("limma", "fgsea", "GSVA", "GSEABase", "BiocParallel", "pracma", "quadprog"), ask = FALSE, update = FALSE)
remotes::install_github("dviraran/xCell@20e2919eefd37e15af35f29f4944e30697098a28", upgrade = "never")
