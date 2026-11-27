#!/usr/bin/env Rscript
# Persistent JSON-line stdin/stdout worker for BPCells (`bpcells-cell`, `bpcells-feature`, `bpcells-cell-h5`, `bpcells-feature-h5`).
#
# Orientation note: BPCells stores matrices as `features x cells`.
#   - Cell-major storage (`bpcells-cell`, `bpcells-cell-h5`) corresponds to BPCells `col` storage order.
#   - Feature-major storage (`bpcells-feature`, `bpcells-feature-h5`) corresponds to BPCells `row` storage order.
#
# Protocol:
#   - Binary arrays move via raw files in `SHM` (first CLI argument) outside R's timer (`prepare` & `fetch`).
#   - `run` invokes `gc(verbose = FALSE)`, then measures `Sys.time()` and `proc.time()` strictly around the BPCells call.

suppressPackageStartupMessages({
  library(BPCells)
  library(jsonlite)
  library(Matrix)
})

args <- commandArgs(trailingOnly = TRUE)
SHM <- args[[1]]
st <- new.env(parent = emptyenv())
st$T <- as.integer(Sys.getenv("SSCM_BENCH_THREADS", "1"))
tok <- new.env(parent = emptyenv())
con_in <- file("stdin", "r")

say <- function(x) {
  cat(toJSON(x, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), "\n", sep = "", file = stdout())
  flush(stdout())
}

now <- function() as.numeric(Sys.time())
cpu_time <- function() {
  p <- proc.time()
  p[["user.self"]] + p[["sys.self"]] + p[["user.child"]] + p[["sys.child"]]
}

rd_bin <- function(s) {
  n <- prod(unlist(s$shape))
  con <- file(s$file, "rb")
  on.exit(close(con))
  v <- switch(
    s$dtype,
    f64 = readBin(con, "double", n = n, size = 8),
    f32 = readBin(con, "double", n = n, size = 4),
    i32 = readBin(con, "integer", n = n, size = 4),
    stop(paste("unsupported binary dtype:", s$dtype))
  )
  sh <- unlist(s$shape)
  if (length(sh) == 2L) {
    v <- matrix(v, nrow = sh[[1]], ncol = sh[[2]], byrow = !identical(s$order, "F"))
  }
  v
}

decode_arg <- function(a) {
  if (is.list(a) && !is.null(a$file)) rd_bin(a) else a
}

wr_bin <- function(name, x, dtype = "f64") {
  f <- file.path(SHM, paste0(name, ".bin"))
  con <- file(f, "wb")
  on.exit(close(con))
  if (dtype == "i32") {
    writeBin(as.integer(x), con, size = 4)
  } else {
    writeBin(as.double(x), con, size = 8)
  }
  sh <- if (is.null(dim(x))) length(x) else dim(x)
  list(file = f, dtype = dtype, shape = as.list(sh), order = "F")
}

# Probe BPCells sample-variance (`n - 1`) vs population-variance (`n`) denominator once at startup
local({
  tm <- as(Matrix::Matrix(matrix(c(1, 0, 2, 0, 0, 3, 0, 4), 2, 4, byrow = TRUE), sparse = TRUE), "dgCMatrix")
  it <- as(tm, "IterableMatrix")
  v <- matrix_stats(it, row_stats = "variance")$row_stats["variance", 1]
  st$ms_n1 <- abs(v - 11 / 12) < 1e-9
  pb <- pseudobulk_matrix(it, factor(c("a", "a", "a", "a")), method = "variance")
  pv <- if (is.list(pb)) pb[["variance"]][1, 1] else pb[1, 1]
  st$pb_n1 <- abs(pv - 11 / 12) < 1e-9
})

ps <- function(x) if (st$T > 1L && ncol(x) >= st$T * 4L) BPCells:::parallel_split(x, st$T, st$T * 4L) else x
n_cells <- function() ncol(st$m)
n_genes <- function() nrow(st$m)
view_of <- function(mode) if (identical(mode, "norm")) st$nrm else st$m
sub_genes <- function(V, g) {
  if (is.null(g) || (length(g) == nrow(V) && identical(as.integer(g), seq_len(nrow(V))))) V else V[g, ]
}

open_any <- function(path, backend) {
  if (identical(backend, "h5")) {
    open_matrix_hdf5(path, group = "matrix")
  } else {
    open_matrix_dir(path)
  }
}

write_any <- function(mat, dst, orient, backend, tmp_dir) {
  unlink(dst, recursive = TRUE)
  if (identical(orient, "feature")) {
    dir.create(tmp_dir, showWarnings = FALSE, recursive = TRUE)
    if (identical(backend, "h5")) {
      tmp_feat <- file.path(tmp_dir, "feat_stage")
      unlink(tmp_feat, recursive = TRUE)
      m_f <- transpose_storage_order(mat, outdir = tmp_feat, tmpdir = file.path(tmp_dir, "sort_work"))
      write_matrix_hdf5(m_f, path = dst, group = "matrix", overwrite = TRUE)
      unlink(tmp_feat, recursive = TRUE)
      how <- "transpose_storage_order + write_matrix_hdf5"
    } else {
      transpose_storage_order(mat, outdir = dst, tmpdir = file.path(tmp_dir, "sort_work"))
      how <- "transpose_storage_order(write_matrix_dir)"
    }
  } else {
    if (identical(backend, "h5")) {
      write_matrix_hdf5(mat, path = dst, group = "matrix", overwrite = TRUE)
      how <- "write_matrix_hdf5"
    } else {
      write_matrix_dir(mat, dir = dst, overwrite = TRUE)
      how <- "write_matrix_dir"
    }
  }
  system("sync")
  how
}

# Build uncompressed source directory outside ingest timer from CSC-transposed count arrays (cells = cols)
stage_uncompressed_source <- function(msg) {
  indptr <- rd_bin(msg$indptr)
  indices <- rd_bin(msg$indices)
  data <- rd_bin(msg$data)
  ng <- as.integer(msg$n_vars)
  nc <- as.integer(msg$n_obs)
  # Construct dgCMatrix of shape `features x cells` (identical buffer layout to cell-major CSR!)
  dgc <- new("dgCMatrix", i = as.integer(indices), p = as.integer(indptr), x = as.numeric(data), Dim = c(ng, nc))
  it <- convert_matrix_type(as(dgc, "IterableMatrix"), "uint32_t")
  unlink(msg$src_dir, recursive = TRUE)
  write_matrix_dir(it, dir = msg$src_dir, compress = FALSE, overwrite = TRUE)
  list(ok = TRUE)
}

merge_source_chunks <- function(msg) {
  ch_dirs <- as.character(msg$chunk_dirs)
  parts <- lapply(ch_dirs, open_matrix_dir)
  merged <- do.call(cbind, parts)
  unlink(msg$src_dir, recursive = TRUE)
  write_matrix_dir(merged, dir = msg$src_dir, compress = FALSE, overwrite = TRUE)
  for (d in ch_dirs) unlink(d, recursive = TRUE)
  list(ok = TRUE)
}

tfidf_view <- function(idf_vec) {
  inv_rs <- ifelse(st$sf > 0, 1e4 / st$sf, 1.0)
  log1p_slow(multiply_rows(multiply_cols(st$m, inv_rs), as.numeric(idf_vec)))
}

# ---------------------------------------------------------------------------
# Timed Operations
# ---------------------------------------------------------------------------

op_write <- function(a) {
  src <- open_matrix_dir(a$src_dir)
  how <- write_any(src, a$dst, a$orient, a$backend, a$tmp_dir)
  list(path = paste0("native:", how), threads = 1L, res = list())
}

op_open <- function(a) {
  st$m <- open_any(a$path, a$backend)
  inv_sf <- ifelse(st$sf > 0, 1.0 / (st$sf / 1e4), 1.0)
  st$nrm <- log1p_slow(multiply_cols(st$m, inv_sf))
  list(path = sprintf("open_matrix_%s(order=%s)", a$backend, storage_order(st$m)), threads = 1L, res = list())
}

op_scan_raw <- function(a) {
  T <- st$T
  if (storage_order(st$m) == "col") {
    s <- matrix_stats(st$m, row_stats = "variance", col_stats = "variance", threads = T)
    r <- s$row_stats; cc <- s$col_stats
  } else {
    r <- matrix_stats(st$m, row_stats = "variance", threads = T)$row_stats
    cc <- matrix_stats(st$m, col_stats = "variance", threads = T)$col_stats
  }
  nc <- n_cells(); ng <- n_genes()
  d <- if (st$ms_n1 && nc > 1L) nc - 1L else max(nc, 1L)
  mts <- if (length(st$mt) == 0L) {
    numeric(nc)
  } else if (storage_order(st$m) == "col") {
    round(matrix_stats(st$m[st$mt, ], col_stats = "mean", threads = T)$col_stats["mean", ] * length(st$mt))
  } else {
    colSums(st$m[st$mt, ])
  }
  gene_mean <- r["mean", ]
  gene_var <- if (nc <= 1L) numeric(ng) else if (st$ms_n1) r["variance", ] * ((nc - 1.0) / nc) else r["variance", ]
  gene_var[is.na(gene_var)] <- 0.0
  res <- list(
    cell_total = round(cc["mean", ] * ng),
    cell_nnz = cc["nonzero", ],
    cell_mt = mts,
    gene_nnz = r["nonzero", ],
    gene_sum = round(gene_mean * nc),
    gene_var = pmax(gene_var, 0)
  )
  list(path = "native:matrix_stats(variance, threads)", threads = T, res = res)
}

op_scan_norm <- function(a) {
  T <- st$T
  r <- matrix_stats(st$nrm, row_stats = "variance", threads = T)$row_stats
  nc <- n_cells()
  v <- if (nc <= 1L) numeric(n_genes()) else if (st$ms_n1) r["variance", ] * ((nc - 1.0) / nc) else r["variance", ]
  v[is.na(v)] <- 0.0
  list(path = "native:matrix_stats(norm, threads)", threads = T, res = list(mean = r["mean", ], var = pmax(v, 0)))
}

op_subset_reduce <- function(a) {
  rows1 <- sort(as.integer(a$rows) + 1L)
  V <- view_of(a$mode)[, rows1, drop = FALSE]
  T_use <- if (storage_order(st$m) == "col") 1L else st$T
  r <- matrix_stats(V, row_stats = "variance", threads = T_use)$row_stats
  nc <- length(rows1)
  v <- if (nc <= 1L) numeric(nrow(V)) else if (st$ms_n1) r["variance", ] * ((nc - 1.0) / nc) else r["variance", ]
  v[is.na(v)] <- 0.0
  list(
    path = "native:matrix_stats(m[, rows], threads)",
    threads = T_use,
    res = list(nnz = r["nonzero", ], mean = r["mean", ], var = pmax(v, 0))
  )
}

op_group_reduce <- function(a) {
  T <- st$T
  lab <- as.integer(a$labels); K <- as.integer(a$n_groups)
  inc <- which(lab >= 0L & lab < K)
  base_mode <- if (identical(a$mode, "center")) "norm" else a$mode
  V <- sub_genes(view_of(base_mode), a$genes)
  is_col_sub <- length(inc) < n_cells()
  if (is_col_sub) V <- V[, inc, drop = FALSE]
  T_pb <- if (is_col_sub && storage_order(st$m) == "col") 1L else T
  f <- droplevels(factor(lab[inc], levels = 0:(K - 1L)))
  n <- tabulate(lab[inc] + 1L, K)
  if (identical(a$mode, "raw")) {
    pb <- pseudobulk_matrix(V, f, method = "sum", threads = T_pb)
    res <- list(n_cells = n, sum = pb)
    path <- "native:pseudobulk_matrix(sum)"
  } else if (identical(a$mode, "center")) {
    mu <- as.numeric(a$mu)
    native_res <- tryCatch({
      Vc <- BPCells::add_rows(V, -mu)
      pb_c <- pseudobulk_matrix(Vc, f, method = c("mean", "variance"), threads = T_pb)
      list(pb = pb_c, mean_m = pb_c$mean, path = "native:pseudobulk_matrix(add_rows(V, -mu_ctrl), mean,variance)")
    }, error = function(e) NULL)
    if (!is.null(native_res)) {
      pb <- native_res$pb
      mean_m <- native_res$mean_m
      path <- native_res$path
    } else {
      pb <- pseudobulk_matrix(V, f, method = c("mean", "variance"), threads = T_pb)
      mean_m <- sweep(pb$mean, 1, mu, "-")
      path <- "algebraic:pseudobulk_matrix(mean,variance) - mu_ctrl"
    }
    var <- pb$variance
    if (st$pb_n1) {
      ng <- n[as.integer(colnames(var)) + 1L]
      fac <- ifelse(ng > 1L, (ng - 1.0) / ng, 0.0)
      var <- sweep(var, 2, fac, "*")
      var[, ng <= 1L] <- 0.0
    }
    mean_m[is.na(mean_m)] <- 0.0
    var[is.na(var)] <- 0.0
    res <- list(n_cells = n, mean = mean_m, var = var)
  } else {
    pb <- pseudobulk_matrix(V, f, method = c("nonzeros", "mean", "variance"), threads = T_pb)
    var <- pb$variance
    if (st$pb_n1) {
      ng <- n[as.integer(colnames(var)) + 1L]
      fac <- ifelse(ng > 1L, (ng - 1.0) / ng, 0.0)
      var <- sweep(var, 2, fac, "*")
      var[, ng <= 1L] <- 0.0
    }
    mean_m <- pb$mean
    mean_m[is.na(mean_m)] <- 0.0
    var[is.na(var)] <- 0.0
    res <- list(n_cells = n, nnz = pb$nonzeros, mean = mean_m, var = var)
    path <- "native:pseudobulk_matrix(nonzeros,mean,variance)"
  }
  list(path = path, threads = T_pb, res = res)
}

run_right_spmm <- function(V, W) {
  if (storage_order(st$m) == "row" && st$T > 1L && nrow(V) >= st$T * 4L) {
    Vs <- BPCells:::parallel_split(V, st$T, st$T)
    kb <- max(1L, min(ncol(W), as.integer(8e9 %/% max(1.0, 8.0 * n_cells() * st$T))))
    y <- matrix(0.0, n_cells(), ncol(W))
    for (c0 in seq(1L, ncol(W), by = kb)) {
      c1 <- min(ncol(W), c0 + kb - 1L)
      y[, c0:c1] <- as.matrix(t(Vs) %*% W[, c0:c1, drop = FALSE])
    }
    y
  } else {
    as.matrix(t(ps(V)) %*% W)
  }
}

op_matmul <- function(a) {
  mode <- if (is.null(a$mode)) "norm" else as.character(a$mode)
  W <- as.matrix(a$w)
  if (identical(mode, "raw")) {
    V <- convert_matrix_type(sub_genes(st$m, a$genes), "double")
    y <- run_right_spmm(V, W)
    return(list(path = "native:t(X_raw) %*% W", threads = st$T, res = list(y = y)))
  }
  if (identical(mode, "tfidf")) {
    V <- sub_genes(tfidf_view(a$idf), a$genes)
    y <- run_right_spmm(V, W)
    return(list(path = "native:t(log1p_tfidf(X)) %*% W", threads = st$T, res = list(y = y)))
  }
  if (identical(mode, "clr_cell")) {
    V <- sub_genes(log1p_slow(multiply_cols(st$m, as.numeric(a$inv_g))), a$genes)
    y <- run_right_spmm(V, W)
    return(list(path = "native:t(log1p_slow(multiply_cols(X, inv_g_row))) %*% W", threads = st$T, res = list(y = y)))
  }
  if (identical(mode, "clr_feature")) {
    V <- sub_genes(log1p_slow(multiply_rows(st$m, as.numeric(a$inv_g))), a$genes)
    y <- run_right_spmm(V, W)
    return(list(path = "native:t(log1p_slow(multiply_rows(X, inv_g_col))) %*% W", threads = st$T, res = list(y = y)))
  }
  if (identical(mode, "center")) {
    mu <- as.numeric(a$mu)
    y_nat <- tryCatch({
      Vc <- sub_genes(BPCells::add_rows(st$nrm, -mu), a$genes)
      run_right_spmm(Vc, W)
    }, error = function(e) NULL)
    if (!is.null(y_nat)) {
      return(list(path = "native:t(add_rows(N, -mu_ctrl)) %*% W", threads = st$T, res = list(y = y_nat)))
    }
    V <- sub_genes(st$nrm, a$genes)
    y <- sweep(run_right_spmm(V, W), 2, as.vector(crossprod(mu, W)), "-")
    return(list(path = "algebraic:t(N) %*% W - 1(mu_ctrl %*% W)", threads = st$T, res = list(y = y)))
  }
  if (identical(mode, "zscore")) {
    mu <- as.numeric(a$mu)
    inv_std <- 1.0 / as.numeric(a$std)
    y_nat <- tryCatch({
      Vz <- sub_genes(multiply_rows(BPCells::add_rows(st$nrm, -mu), inv_std), a$genes)
      run_right_spmm(Vz, W)
    }, error = function(e) NULL)
    if (!is.null(y_nat)) {
      return(list(path = "native:t(multiply_rows(add_rows(N, -mu_g), 1/std_g)) %*% W", threads = st$T, res = list(y = y_nat)))
    }
    V <- sub_genes(st$nrm, a$genes)
    W_sc <- sweep(W, 1, inv_std, "*")
    y <- sweep(run_right_spmm(V, W_sc), 2, as.vector(crossprod(mu * inv_std, W)), "-")
    return(list(path = "algebraic:t(N) %*% (W/std_g) - 1((mu_g/std_g) %*% W)", threads = st$T, res = list(y = y)))
  }
  V <- sub_genes(st$nrm, a$genes)
  y <- run_right_spmm(V, W)
  list(path = "native:t(N) %*% W", threads = st$T, res = list(y = y))
}

op_rmatmul <- function(a) {
  V <- sub_genes(st$nrm, a$genes)
  has_row_sub <- !is.null(a$rows)
  if (has_row_sub) {
    V <- V[, as.integer(a$rows) + 1L, drop = FALSE]
  }
  V_use <- if (has_row_sub && storage_order(st$m) == "col") V else ps(V)
  z <- as.matrix(V_use %*% as.matrix(a$u))
  list(path = "native:N %*% U", threads = if (has_row_sub && storage_order(st$m) == "col") 1L else st$T, res = list(z = z))
}

op_gram <- function(a) {
  base_V <- if (identical(a$mode, "tfidf")) tfidf_view(a$idf) else st$nrm
  V <- sub_genes(base_V, a$genes)
  g <- length(a$genes)
  if (storage_order(st$m) == "row") {
    x <- as(V, "dgCMatrix")
    G <- as.matrix(tcrossprod(x))
    cs <- rowSums(x)
  } else {
    G <- matrix(0.0, g, g)
    cs <- numeric(g)
    step <- max(1L, as.integer(2^24 %/% max(g, 1L)))
    nc <- n_cells()
    for (s in seq(1L, nc, by = step)) {
      e <- min(nc, s + step - 1L)
      d <- as.matrix(V[, s:e, drop = FALSE])
      cs <- cs + rowSums(d)
      G <- G + tcrossprod(d)
    }
  }
  list(path = "generic-R:gram(tcrossprod)", threads = st$T, res = list(g = G, col_sum = cs))
}

op_read_rows <- function(a) {
  V <- sub_genes(view_of(a$mode), a$genes)
  if (!is.null(a$rows)) {
    V <- V[, as.integer(a$rows) + 1L]
  }
  # Convert `features x sel_cells` to dgCMatrix: its `@p`, `@i`, `@x` ARE the exact CSR `(indptr, indices, data)` of `sel_cells x features`!
  dgc <- as(V, "dgCMatrix")
  list(path = "native:as(V[genes, rows], dgCMatrix)", threads = 1L, res = list(dgc = dgc))
}

op_read_cols <- function(a) {
  V <- view_of(a$mode)[a$genes, , drop = FALSE]
  if (isTRUE(a$dense)) {
    x <- matrix(t(as.matrix(V)), nrow = n_cells(), ncol = length(a$genes))
    list(path = "native:t(as.matrix(V[genes, ]))" , threads = 1L, res = list(dense = x))
  } else {
    tx <- t(as(V, "dgCMatrix"))
    list(path = "native:t(as(V[genes, ], dgCMatrix))", threads = 1L, res = list(csc = tx))
  }
}

op_batches <- function(a) {
  V <- sub_genes(view_of(a$mode), a$genes)
  V <- convert_matrix_type(V, if (identical(a$mode, "norm")) "double" else "uint32_t")
  dimnames(V) <- list(NULL, NULL)
  ends <- cumsum(as.integer(a$lens))
  starts <- ends - as.integer(a$lens) + 1L
  nb <- length(ends)
  sums <- numeric(nb)
  t0 <- now(); done <- 0L; partial <- FALSE
  samp_dgc <- NULL
  for (b in seq_len(nb)) {
    r1 <- as.integer(a$flat_rows[starts[b]:ends[b]]) + 1L
    x <- write_matrix_memory(V[, r1, drop = FALSE], compress = FALSE)
    sums[b] <- sum(as.numeric(x@val))
    if (b == 1L) samp_dgc <- as(V[, r1, drop = FALSE], "dgCMatrix")
    done <- b
    if (!is.null(a$deadline) && (now() - t0) > as.numeric(a$deadline)) {
      partial <- TRUE
      break
    }
  }
  list(
    path = "native:write_matrix_memory(V[, batch], compress=FALSE)",
    threads = 1L,
    partial = partial,
    res = list(sums = sums[seq_len(done)], done = done, samp = samp_dgc)
  )
}

op_dense_batches <- function(a) {
  V <- sub_genes(st$nrm, a$genes)
  mu <- as.numeric(a$mu)
  has_std <- !is.null(a$std)
  inv_std <- if (has_std) 1.0 / as.numeric(a$std) else NULL
  V_lazy <- tryCatch({
    Vt <- BPCells::add_rows(V, -mu)
    if (has_std) multiply_rows(Vt, inv_std) else Vt
  }, error = function(e) NULL)
  ends <- cumsum(as.integer(a$lens))
  starts <- ends - as.integer(a$lens) + 1L
  nb <- length(ends)
  sums <- numeric(nb)
  t0 <- now(); done <- 0L; partial <- FALSE
  samp_dense <- NULL
  used_lazy <- FALSE
  for (b in seq_len(nb)) {
    r1 <- as.integer(a$flat_rows[starts[b]:ends[b]]) + 1L
    d <- NULL
    if (!is.null(V_lazy)) {
      d <- tryCatch(t(as.matrix(V_lazy[, r1, drop = FALSE])), error = function(e) NULL)
      if (!is.null(d)) used_lazy <- TRUE else V_lazy <- NULL
    }
    if (is.null(d)) {
      d <- sweep(t(as.matrix(V[, r1, drop = FALSE])), 2, mu, "-")
      if (has_std) d <- sweep(d, 2, inv_std, "*")
    }
    sums[b] <- sum(d)
    if (b == 1L) samp_dense <- d
    done <- b
    if (!is.null(a$deadline) && (now() - t0) > as.numeric(a$deadline)) {
      partial <- TRUE
      break
    }
  }
  how <- if (used_lazy) {
    if (has_std) "native:t(as.matrix(((N_hvg - mu)/std)[, batch]))" else "native:t(as.matrix((N_hvg - mu)[, batch]))"
  } else {
    if (has_std) "algebraic:(t(as.matrix(N_hvg[, batch])) - mu)/std" else "algebraic:t(as.matrix(N_hvg[, batch])) - mu"
  }
  list(
    path = how,
    threads = 1L,
    partial = partial,
    res = list(sums = sums[seq_len(done)], done = done, samp_dense = samp_dense)
  )
}

op_shuffle_rewrite <- function(a) {
  V <- st$m[, as.integer(a$rows) + 1L]
  how <- write_any(V, a$dst, a$orient, a$backend, a$tmp_dir)
  list(path = paste0("native:lazy_subset + ", how), threads = 1L, res = list())
}

op_concat_shards <- function(a) {
  G_u <- as.integer(a$n_cols)
  sh_paths <- as.character(a$shard_paths)
  col_maps <- a$shard_cols
  lazy_how <- tryCatch({
    parts <- vector("list", length(sh_paths))
    for (i in seq_along(sh_paths)) {
      m_i <- open_any(sh_paths[[i]], a$backend)
      u_cols <- as.integer(decode_arg(col_maps[[i]])) + 1L
      nc_i <- ncol(m_i)
      missing_cols <- setdiff(seq_len(G_u), u_cols)
      if (length(missing_cols) == 0L) {
        parts[[i]] <- m_i[order(u_cols), ]
      } else {
        z_dgc <- Matrix::sparseMatrix(i = integer(0), j = integer(0), x = numeric(0), dims = c(length(missing_cols), nc_i), repr = "C")
        z_it <- convert_matrix_type(as(z_dgc, "IterableMatrix"), "uint32_t")
        parts[[i]] <- rbind(m_i, z_it)[order(c(u_cols, missing_cols)), ]
      }
    }
    merged <- do.call(cbind, parts)
    w_how <- write_any(merged, a$dst, a$orient, a$backend, a$tmp_dir)
    paste0("native:lazy_rbind_remap + cbind_shards + ", w_how)
  }, error = function(e) NULL)
  if (!is.null(lazy_how)) {
    return(list(path = lazy_how, threads = 1L, res = list()))
  }
  parts <- vector("list", length(sh_paths))
  for (i in seq_along(sh_paths)) {
    m_i <- open_any(sh_paths[[i]], a$backend)
    u_cols <- as.integer(decode_arg(col_maps[[i]])) + 1L
    nc_i <- ncol(m_i)
    dgT <- as(as(m_i, "dgCMatrix"), "TsparseMatrix")
    remapped <- Matrix::sparseMatrix(
      i = u_cols[dgT@i + 1L],
      j = dgT@j + 1L,
      x = dgT@x,
      dims = c(G_u, nc_i),
      index1 = TRUE,
      repr = "C"
    )
    parts[[i]] <- convert_matrix_type(as(remapped, "IterableMatrix"), "uint32_t")
  }
  merged <- do.call(cbind, parts)
  how <- write_any(merged, a$dst, a$orient, a$backend, a$tmp_dir)
  list(path = paste0("generic-R:cbind_shards + ", how), threads = 1L, res = list())
}

sig_tie <- function(n1, n2, tie) {
  n <- n1 + n2
  v <- (n1 * n2 / 12.0) * ((n + 1.0) - tie / (n * (n - 1.0)))
  ok <- n1 > 0 & n2 > 0 & n >= 2 & is.finite(v) & v > 0
  out <- numeric(length(v)); out[ok] <- sqrt(v[ok]); out
}

op_group_ranks <- function(a) {
  lab <- as.integer(a$labels); K <- as.integer(a$n_groups); ref <- as.integer(a$ref_group)
  inc <- which(lab >= 0L & lab < K)
  li <- lab[inc]
  n_g <- tabulate(li + 1L, K)
  N_act <- sum(n_g)
  V <- st$nrm
  if (length(inc) < n_cells()) V <- V[, inc]
  G <- n_genes()
  U <- matrix(0.0, K, G); Z <- matrix(0.0, K, G)
  step <- max(1L, min(G, 256L))
  t0 <- now(); partial <- FALSE; done_genes <- 0L
  for (g0 in seq(1L, G, by = step)) {
    g1 <- min(G, g0 + step - 1L)
    blk <- t(as.matrix(V[g0:g1, , drop = FALSE]))
    for (jj in seq_len(g1 - g0 + 1L)) {
      j <- g0 + jj - 1L
      col_v <- blk[, jj]
      if (ref < 0L) {
        rk <- rank(col_v, ties.method = "average")
        t_cnt <- tabulate(match(col_v, unique(col_v)))
        tie <- sum(as.numeric(t_cnt)^3 - t_cnt)
        agg <- rowsum(rk, li)
        rs <- numeric(K); rs[as.integer(rownames(agg)) + 1L] <- agg[, 1]
        u <- rs - 0.5 * n_g * (n_g + 1.0)
        s <- sig_tie(n_g, N_act - n_g, tie)
        U[, j] <- u
        Z[, j] <- ifelse(s > 0, (u - 0.5 * n_g * (N_act - n_g)) / s, 0.0)
      } else {
        ref_m <- li == ref
        n2 <- sum(ref_m)
        if (n2 > 0L) {
          for (k0 in seq_len(K) - 1L) {
            if (k0 == ref || n_g[k0 + 1L] == 0L) next
            fg_m <- li == k0
            n1 <- n_g[k0 + 1L]
            comb <- c(col_v[fg_m], col_v[ref_m])
            rk <- rank(comb, ties.method = "average")
            t_cnt <- tabulate(match(comb, unique(comb)))
            tie <- sum(as.numeric(t_cnt)^3 - t_cnt)
            u <- sum(rk[seq_len(n1)]) - 0.5 * n1 * (n1 + 1.0)
            s <- sig_tie(n1, n2, tie)
            U[k0 + 1L, j] <- u
            Z[k0 + 1L, j] <- if (s > 0) (u - 0.5 * n1 * n2) / s else 0.0
          }
        }
      }
      done_genes <- j
      if (!is.null(a$deadline) && (jj %% 8L == 0L) && (now() - t0) > as.numeric(a$deadline)) {
        partial <- TRUE
        break
      }
    }
    if (partial) break
  }
  list(path = "generic-R:ranks(gene_blocks)", threads = 1L, partial = partial, res = list(u = U, z = Z, done_genes = done_genes))
}

op_svds_wide <- function(a) {
  V <- sub_genes(tfidf_view(a$idf), a$genes)
  k <- as.integer(a$k)
  mu <- matrix_stats(V, row_stats = "mean", threads = st$T)$row_stats["mean", ]
  Vc <- BPCells::add_rows(V, -mu)
  sv <- BPCells::svds(Vc, k = k, threads = st$T)
  # V is features x cells, so sv$u is features x k (loadings) and sv$v is cells x k
  scores <- sweep(sv$v, 2, sv$d, "*")
  comps <- t(sv$u)
  var_v <- (sv$d^2) / max(n_cells() - 1.0, 1.0)
  list(
    path = "native:BPCells::svds(add_rows(tfidf_wide, -mu), threads)",
    threads = st$T,
    res = list(scores = scores, comps = comps, svals = sv$d, var = var_v)
  )
}

OPS <- list(
  write = op_write,
  open = op_open,
  scan_raw = op_scan_raw,
  scan_norm = op_scan_norm,
  subset_reduce = op_subset_reduce,
  group_reduce = op_group_reduce,
  matmul = op_matmul,
  rmatmul = op_rmatmul,
  gram = op_gram,
  svds_wide = op_svds_wide,
  read_rows = op_read_rows,
  read_cols = op_read_cols,
  batches = op_batches,
  dense_batches = op_dense_batches,
  shuffle_rewrite = op_shuffle_rewrite,
  concat_shards = op_concat_shards,
  group_ranks = op_group_ranks
)

fetch_outputs <- function(op, a, res_env) {
  empty_named <- setNames(list(), character(0))
  r <- res_env$res
  if (op %in% c("write", "open", "shuffle_rewrite", "concat_shards")) return(empty_named)
  if (op == "group_ranks") return(list(u = wr_bin("u", r$u), z = wr_bin("z", r$z), done_genes = r$done_genes))
  if (op %in% c("scan_raw", "scan_norm", "subset_reduce")) {
    return(lapply(setNames(names(r), names(r)), function(k) wr_bin(k, r[[k]])))
  }
  if (op == "group_reduce") {
    K <- as.integer(a$n_groups)
    full_mat <- function(m) {
      out <- matrix(0.0, K, nrow(m))
      cn <- as.integer(colnames(m))
      mm <- t(as.matrix(m)); mm[is.na(mm)] <- 0.0
      out[cn + 1L, ] <- mm
      out
    }
    o <- list(n_cells = wr_bin("n_cells", r$n_cells, "f64"))
    for (k in setdiff(names(r), "n_cells")) o[[k]] <- wr_bin(k, full_mat(r[[k]]))
    return(o)
  }
  if (op == "matmul") return(list(y = wr_bin("y", r$y)))
  if (op == "rmatmul") return(list(z = wr_bin("z", r$z)))
  if (op == "gram") return(list(g = wr_bin("g", r$g), col_sum = wr_bin("col_sum", r$col_sum)))
  if (op == "svds_wide") {
    return(list(
      scores = wr_bin("scores", r$scores),
      comps = wr_bin("comps", r$comps),
      svals = wr_bin("svals", r$svals),
      var = wr_bin("var", r$var)
    ))
  }
  if (op == "read_rows") {
    dgc <- r$dgc
    return(list(
      indptr = wr_bin("indptr", dgc@p, "f64"),
      indices = wr_bin("indices", dgc@i, "i32"),
      data = wr_bin("data", dgc@x, "f64")
    ))
  }
  if (op == "read_cols") {
    if (!is.null(r$dense)) return(list(dense = wr_bin("dense", r$dense)))
    csc <- r$csc
    return(list(
      indptr = wr_bin("indptr", csc@p, "f64"),
      indices = wr_bin("indices", csc@i, "i32"),
      data = wr_bin("data", csc@x, "f64")
    ))
  }
  if (op == "batches") {
    out <- list(sums = wr_bin("sums", r$sums, "f64"), done = r$done)
    if (!is.null(r$samp)) {
      out$samp_ip <- wr_bin("samp_ip", r$samp@p, "f64")
      out$samp_idx <- wr_bin("samp_idx", r$samp@i, "i32")
      out$samp_dat <- wr_bin("samp_dat", r$samp@x, "f64")
    }
    return(out)
  }
  if (op == "dense_batches") {
    out <- list(sums = wr_bin("sums", r$sums, "f64"), done = r$done)
    if (!is.null(r$samp_dense)) {
      out$samp_dense <- wr_bin("samp_dense", r$samp_dense, "f64")
    }
    return(out)
  }
  empty_named
}

repeat {
  line <- readLines(con_in, n = 1L)
  if (!length(line)) break
  msg <- fromJSON(line, simplifyVector = TRUE, simplifyDataFrame = FALSE)
  cmd <- msg$cmd
  if (identical(cmd, "quit")) break
  ans <- tryCatch({
    if (identical(cmd, "ping")) {
      list(
        ok = TRUE,
        pid = Sys.getpid(),
        threads = st$T,
        bpcells = as.character(packageVersion("BPCells")),
        r = R.version.string
      )
    } else if (identical(cmd, "threads")) {
      st$T <- as.integer(msg$n)
      list(ok = TRUE)
    } else if (identical(cmd, "ctx")) {
      st$sf <- rd_bin(msg$sf)
      st$mt <- if (!is.null(msg$mt)) rd_bin(msg$mt) + 1L else integer(0)
      list(ok = TRUE)
    } else if (identical(cmd, "stage_source")) {
      stage_uncompressed_source(msg)
    } else if (identical(cmd, "merge_source_chunks")) {
      merge_source_chunks(msg)
    } else if (identical(cmd, "prepare")) {
      a <- lapply(msg$args, decode_arg)
      if (!is.null(a$genes)) a$genes <- as.integer(a$genes) + 1L
      assign(msg$token, list(op = msg$op, a = a), envir = tok)
      list(ok = TRUE)
    } else if (identical(cmd, "run")) {
      e <- get(msg$token, envir = tok)
      invisible(gc(verbose = FALSE))
      t0 <- now(); c0 <- cpu_time()
      res <- OPS[[e$op]](e$a)
      el <- now() - t0; cu <- cpu_time() - c0
      e$res <- res
      assign(msg$token, e, envir = tok)
      list(ok = TRUE, elapsed = el, cpu = cu, path = res$path, partial = isTRUE(res$partial))
    } else if (identical(cmd, "fetch")) {
      e <- get(msg$token, envir = tok)
      list(ok = TRUE, outputs = fetch_outputs(e$op, e$a, e$res))
    } else if (identical(cmd, "release")) {
      if (exists(msg$token, envir = tok)) rm(list = msg$token, envir = tok)
      invisible(gc(verbose = FALSE))
      list(ok = TRUE)
    } else {
      stop(paste("unknown command:", cmd))
    }
  }, error = function(err) {
    list(ok = FALSE, error = conditionMessage(err))
  })
  say(ans)
}
