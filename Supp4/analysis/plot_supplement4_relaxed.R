library(ggplot2)
library(patchwork)
library(statmod)

script_argument <- commandArgs(trailingOnly = FALSE)[grep("--file=", commandArgs(trailingOnly = FALSE))]
script_path <- sub("^--file=", "", script_argument)
root <- normalizePath(file.path(dirname(script_path), "../../.."))
raw_root <- file.path(root, "results", "raw", "E")
fit_root <- file.path(raw_root, "monotonicity_sensitivity")
materials <- file.path(root, "manuscript", "materials")
previews <- file.path(root, "results", "ana", "E", "previews")
dir.create(materials, recursive = TRUE, showWarnings = FALSE)
dir.create(previews, recursive = TRUE, showWarnings = FALSE)

theme_scrm <- function(base_size = 9) {
  theme_classic(base_family = "Times", base_size = base_size) +
    theme(
      axis.line = element_line(linewidth = 0.35),
      axis.ticks = element_line(linewidth = 0.35),
      legend.position = "bottom",
      legend.box.spacing = unit(0, "pt"),
      legend.margin = margin(t = -2, unit = "pt"),
      panel.spacing = unit(6, "pt"),
      plot.margin = margin(4, 5, 2, 5, unit = "pt")
    )
}

read_unit <- function(unit) {
  directory <- file.path(fit_root, unit, "SCRM_flagged_items_free")
  parameters <- read.csv(file.path(directory, "item_parameters.csv"), check.names = FALSE)
  increments <- read.csv(file.path(directory, "channel_increments.csv"), check.names = FALSE)
  metadata <- read.csv(file.path(raw_root, "data", unit, "item_metadata.csv"), check.names = FALSE)
  states <- read.csv(file.path(raw_root, "data", unit, "category_map.csv"), check.names = FALSE)
  summary_text <- paste(readLines(file.path(directory, "summary.json"), warn = FALSE), collapse = "")
  rho <- as.numeric(sub('.*"cov_est"[[:space:]]*:[[:space:]]*([-0-9.eE]+).*', "\\1", summary_text))
  negative_s_items <- sort(unique(increments$item[increments$channel == "s" & increments$increment < -1e-6]))
  negative_r_items <- sort(unique(increments$item[increments$channel == "r" & increments$increment < -1e-6]))
  list(
    parameters = parameters,
    increments = increments,
    metadata = metadata,
    states = states,
    rho = rho,
    negative_s_items = negative_s_items,
    negative_r_items = negative_r_items
  )
}

units <- list(Unit1 = read_unit("Unit1"), Unit2 = read_unit("Unit2"))

parameter_long <- do.call(rbind, lapply(names(units), function(unit) {
  data <- units[[unit]]$parameters
  data$unit <- unit
  data$item_number <- data$item
  data$channel <- ifelse(grepl("^A_s", data$parameter), "lambda",
                         ifelse(grepl("^R_r", data$parameter), "zeta", "tau"))
  data$negative_sequence <-
    (data$channel == "lambda" & data$item %in% units[[unit]]$negative_s_items) |
    (data$channel == "zeta" & data$item %in% units[[unit]]$negative_r_items)
  data$position <- ave(data$parameter_index, data$item, data$channel, FUN = function(x) seq_along(x))
  data
}))

channel_labels <- c(lambda = expression(lambda[s]), zeta = expression(zeta[r]), tau = expression(tau[u]))
x_labels <- c(lambda = "Ordered s level position", zeta = "Ordered r level position", tau = "State position")

parameter_panels <- list()
for (unit in names(units)) {
  for (channel in c("lambda", "zeta", "tau")) {
    data <- parameter_long[parameter_long$unit == unit & parameter_long$channel == channel, ]
    means <- aggregate(value ~ position, data = data, FUN = mean)
    plot <- ggplot(data, aes(position, value, group = item_number)) +
      geom_hline(yintercept = 0, color = "grey45", linewidth = 0.35, linetype = "dotted") +
      geom_line(aes(color = negative_sequence), linewidth = 0.55, alpha = 0.90) +
      geom_line(data = means, aes(position, value, group = 1), inherit.aes = FALSE,
                color = "black", linewidth = 0.95) +
      geom_point(data = means, aes(position, value), inherit.aes = FALSE,
                 color = "black", size = 1.35) +
      scale_color_manual(values = c(`FALSE` = "grey62", `TRUE` = "#C7332E"),
                         breaks = c(FALSE, TRUE),
                         labels = c("Other channel sequence", "Channel sequence with negative increment")) +
      scale_x_continuous(breaks = sort(unique(data$position)), expand = expansion(mult = c(.04, .04))) +
      labs(x = x_labels[[channel]], y = NULL,
           title = if (unit == "Unit1") channel_labels[[channel]] else NULL) +
      theme_scrm(8.5) +
      theme(
        plot.title = element_text(hjust = .5, size = 10),
        legend.position = "none"
      )
    if (channel == "lambda") {
      plot <- plot + labs(y = if (unit == "Unit1") "Test Unit 1" else "Test Unit 2") +
        theme(axis.title.y = element_text(size = 10, angle = 90, margin = margin(r = 7)))
    }
    parameter_panels[[paste(unit, channel, sep = "_")]] <- plot
  }
}

slopes_plot <- (
  parameter_panels$Unit1_lambda + parameter_panels$Unit1_zeta + parameter_panels$Unit1_tau +
  parameter_panels$Unit2_lambda + parameter_panels$Unit2_zeta + parameter_panels$Unit2_tau +
  plot_layout(ncol = 3)
)

ggsave(file.path(materials, "supp4_selective_scrm_parameters.pdf"), slopes_plot,
       width = 8.4, height = 5.6, device = cairo_pdf)
ggsave(file.path(previews, "supp4_selective_scrm_parameters.png"), slopes_plot,
       width = 8.4, height = 5.6, dpi = 220)

parse_item_parameters <- function(parameters, item) {
  data <- parameters[parameters$item == item, ]
  b <- data$value[grepl("^b_", data$parameter)]
  lambda_rows <- data[grepl("^A_s", data$parameter), ]
  zeta_rows <- data[grepl("^R_r", data$parameter), ]
  lambda <- setNames(lambda_rows$value, sub("^A_s", "", lambda_rows$parameter))
  zeta <- setNames(zeta_rows$value, sub("^R_r", "", zeta_rows$parameter))
  list(b = b, lambda = lambda, zeta = zeta)
}

softmax_rows <- function(eta) {
  eta <- eta - apply(eta, 1, max)
  exp_eta <- exp(eta)
  exp_eta / rowSums(exp_eta)
}

compute_scf <- function(unit_data) {
  quadrature <- gauss.quad.prob(101, dist = "normal")
  grid <- seq(-4, 4, length.out = 401)
  sigma <- sqrt(1 - unit_data$rho^2)
  rows <- list()
  item_count <- max(unit_data$parameters$item)
  for (item in seq_len(item_count)) {
    states <- unit_data$states[unit_data$states$item == paste0("I", item), ]
    item_parameters <- parse_item_parameters(unit_data$parameters, item)
    state_lambda <- unname(item_parameters$lambda[as.character(states$s)])
    state_zeta <- unname(item_parameters$zeta[as.character(states$r)])
    ss <- numeric(length(grid))
    sr <- numeric(length(grid))
    for (index in seq_along(grid)) {
      phi <- grid[index]
      theta_nodes <- unit_data$rho * phi + sigma * quadrature$nodes
      eta_s <- matrix(item_parameters$b + state_lambda * phi,
                      nrow = length(theta_nodes), ncol = nrow(states), byrow = TRUE) +
        outer(theta_nodes, state_zeta)
      ss[index] <- sum(quadrature$weights * as.vector(softmax_rows(eta_s) %*% states$s))

      theta <- grid[index]
      phi_nodes <- unit_data$rho * theta + sigma * quadrature$nodes
      eta_r <- matrix(item_parameters$b + state_zeta * theta,
                      nrow = length(phi_nodes), ncol = nrow(states), byrow = TRUE) +
        outer(phi_nodes, state_lambda)
      sr[index] <- sum(quadrature$weights * as.vector(softmax_rows(eta_r) %*% states$r))
    }
    item_label <- paste0("Item ", item, " (", unit_data$metadata$n_options[item], "-",
                         unit_data$metadata$n_correct_options[item], ")")
    rows[[item]] <- rbind(
      data.frame(item = item, item_label = item_label, latent = grid, value = ss,
                 curve = if (item %in% unit_data$negative_s_items) "s_negative" else "s"),
      data.frame(item = item, item_label = item_label, latent = grid, value = sr,
                 curve = if (item %in% unit_data$negative_r_items) "r_negative" else "r")
    )
  }
  do.call(rbind, rows)
}

plot_scf <- function(unit, unit_data) {
  curves <- compute_scf(unit_data)
  item_levels <- unique(curves$item_label[order(curves$item)])
  curves$item_label <- factor(curves$item_label, levels = item_levels)
  curve_levels <- c("s", "r", "s_negative", "r_negative")
  curves$curve <- factor(curves$curve, levels = curve_levels)
  key_lines <- transform(unit_data$metadata,
                         item = unit_item_index_1based,
                         item_label = paste0("Item ", unit_item_index_1based, " (", n_options, "-", n_correct_options, ")"),
                         value = n_correct_options)
  key_lines$item_label <- factor(key_lines$item_label, levels = item_levels)
  plot <- ggplot(curves, aes(latent, value, color = curve, linetype = curve, group = curve)) +
    geom_segment(data = key_lines, aes(x = -Inf, xend = Inf, y = value, yend = value),
                 inherit.aes = FALSE, color = "grey55", linewidth = 0.30, linetype = "dotted") +
    geom_hline(yintercept = 0, color = "grey75", linewidth = 0.25) +
    geom_line(linewidth = 0.62) +
    facet_wrap(~item_label, ncol = 5) +
    scale_color_manual(
      values = c(s = "black", r = "grey35", s_negative = "#C7332E", r_negative = "#C7332E"),
      labels = c(s = expression(S[s](phi)), r = expression(S[r](theta)),
                 s_negative = expression(S[s](phi) * ", negative-" * Delta * lambda * " channel"),
                 r_negative = expression(S[r](theta) * ", negative-" * Delta * zeta * " channel"))
    ) +
    scale_linetype_manual(values = c(s = "solid", r = "dashed", s_negative = "solid", r_negative = "dashed"),
                          labels = c(s = expression(S[s](phi)), r = expression(S[r](theta)),
                                     s_negative = expression(S[s](phi) * ", negative-" * Delta * lambda * " channel"),
                                     r_negative = expression(S[r](theta) * ", negative-" * Delta * zeta * " channel"))) +
    scale_x_continuous(breaks = c(-4, -2, 0, 2, 4)) +
    labs(x = expression(phi~"(for "*S[s]*") / "*theta~"(for "*S[r]*")"),
         y = "Expected score", color = NULL, linetype = NULL) +
    theme_scrm(8.3) +
    theme(
      strip.background = element_blank(),
      strip.text = element_text(size = 8.5),
      legend.text = element_text(size = 8.2),
      legend.key.width = unit(20, "pt"),
      panel.border = element_blank()
    )
  height <- if (unit == "Unit1") 7.45 else 5.15
  filename <- paste0("supp4_selective_scf_", tolower(unit))
  ggsave(file.path(materials, paste0(filename, ".pdf")), plot,
         width = 11.82, height = height, device = cairo_pdf)
  ggsave(file.path(previews, paste0(filename, ".png")), plot,
         width = 11.82, height = height, dpi = 220)
}

python_script <- file.path(root, "results", "ana", "E", "plot_supplement4_scfs.py")
python_status <- system2("python", python_script)
if (python_status != 0) {
  stop("Supplement 4 SCF comparison plotting failed.")
}

cat("Wrote Supplement 4 selective-relaxation parameter and SCF comparison figures.\n")
