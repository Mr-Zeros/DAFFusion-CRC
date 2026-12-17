read_matrix <- function(path) {
    table <- read.csv(path, check.names = FALSE, colClasses = "character")
    stopifnot(ncol(table) > 1, !anyDuplicated(table[[1]]), !anyDuplicated(names(table)[-1]))
    x <- as.matrix(table[-1])
    storage.mode(x) <- "double"
    rownames(x) <- table[[1]]
    stopifnot(all(is.finite(x)))
    x
}

risk_groups <- function(expr, risks) {
    ids <- colnames(expr)
    stopifnot(!anyDuplicated(risks$case_id), all(ids %in% risks$case_id))
    r <- as.numeric(risks$risk[match(ids, risks$case_id)])
    stopifnot(all(is.finite(r)))
    group <- factor(ifelse(r > median(r), "high", "low"), levels = c("low", "high"))
    stopifnot(all(table(group) >= 2))
    data.frame(case_id = ids, risk = r, group = group)
}

differential <- function(x, group) {
    design <- model.matrix(~ group)
    fit <- limma::eBayes(limma::lmFit(x, design))
    result <- limma::topTable(fit, coef = 2, number = Inf, adjust.method = "BH", sort.by = "P")
    result$gene <- rownames(result)
    result$significant <- abs(result$logFC) > 1 & result$adj.P.Val < 0.05
    result
}

enrichment <- function(de, sets) {
    ranking <- setNames(de$t, de$gene)
    ranking <- sort(ranking[is.finite(ranking)], decreasing = TRUE)
    results <- fgsea::fgseaMultilevel(
        pathways = sets, stats = ranking, minSize = 5, maxSize = min(500, length(ranking) - 1),
        eps = 0, nPermSimple = 10000, BPPARAM = BiocParallel::SerialParam()
    )
    results <- as.data.frame(results)
    results$leadingEdge <- vapply(results$leadingEdge, paste, collapse = "|", FUN.VALUE = character(1))
    results[order(results$padj), ]
}

single_sample <- function(expr, sets) {
    if ("ssgseaParam" %in% getNamespaceExports("GSVA")) {
        params <- GSVA::ssgseaParam(exprData = expr, geneSets = sets, minSize = 3)
        GSVA::gsva(params, verbose = FALSE, BPPARAM = BiocParallel::SerialParam())
    } else {
        GSVA::gsva(expr, sets, method = "ssgsea", min.sz = 3, parallel.sz = 1, verbose = FALSE)
    }
}

immune_tests <- function(scores, groups) {
    scores <- scores[, groups$case_id, drop = FALSE]
    high <- groups$group == "high"
    p <- apply(scores, 1, function(s) {
        if (length(unique(s)) < 2) return(1)
        wilcox.test(s[high], s[!high], alternative = "two.sided", exact = FALSE)$p.value
    })
    data.frame(signature = rownames(scores),
               high = apply(scores[, high, drop = FALSE], 1, median),
               low = apply(scores[, !high, drop = FALSE], 1, median),
               p = p, fdr = p.adjust(p, "BH"))
}

run_expression <- function(expr, risks, pathways, immune, output, xcell = FALSE, seed = 42) {
    stopifnot(requireNamespace("GSVA", quietly = TRUE))
    set.seed(seed)
    BiocParallel::register(BiocParallel::SerialParam())
    dir.create(output, recursive = TRUE, showWarnings = FALSE)
    stopifnot(!anyDuplicated(rownames(expr)), !anyDuplicated(colnames(expr)), all(is.finite(expr)))
    groups <- risk_groups(expr, risks)
    de <- differential(expr, groups$group)
    gsea <- enrichment(de, pathways)
    scores <- list(ssgsea = single_sample(expr, immune))
    if (xcell) {
        if (length(intersect(rownames(expr), xCell::xCell.data$genes)) < 5000L) stop("xCell gene coverage")
        reference <- xCell::xCell.data
        scores$xcell <- as.matrix(xCell::xCellAnalysis(
            expr, signatures = reference$signatures, genes = reference$genes,
            spill = reference$spill, rnaseq = TRUE, parallel.sz = 1
        ))
    }
    write.csv(groups, file.path(output, "groups.csv"), row.names = FALSE)
    write.csv(de, file.path(output, "limma.csv"), row.names = FALSE)
    write.csv(de[de$significant, ], file.path(output, "deg.csv"), row.names = FALSE)
    write.csv(gsea, file.path(output, "fgsea.csv"), row.names = FALSE)
    for (name in names(scores)) {
        value <- scores[[name]]
        stopifnot(is.matrix(value), all(groups$case_id %in% colnames(value)), all(is.finite(value)))
        write.csv(value, file.path(output, paste0(name, ".csv")))
        results <- immune_tests(value, groups)
        write.csv(results, file.path(output, paste0(name, "_tests.csv")), row.names = FALSE)
    }
    if (all(c("GZMA", "PRF1") %in% rownames(expr))) {
        cyt <- matrix(colMeans(expr[c("GZMA", "PRF1"), , drop = FALSE]), nrow = 1,
                      dimnames = list("log2_CYT", colnames(expr)))
        write.csv(cyt, file.path(output, "cytolytic.csv"))
        write.csv(immune_tests(cyt, groups), file.path(output, "cytolytic_tests.csv"), row.names = FALSE)
    }
    invisible(list(de = de, gsea = gsea, scores = scores, groups = groups))
}

if (sys.nframe() == 0) {
    args <- commandArgs(trailingOnly = TRUE)
    stopifnot(length(args) >= 5)
    sets <- unlist(lapply(strsplit(args[3], ",", fixed = TRUE)[[1]], fgsea::gmtPathways), recursive = FALSE)
    stopifnot(!anyDuplicated(names(sets)))
    run_expression(read_matrix(args[1]), read.csv(args[2], colClasses = "character"),
                   sets, fgsea::gmtPathways(args[4]), args[5], "--xcell" %in% args)
}
