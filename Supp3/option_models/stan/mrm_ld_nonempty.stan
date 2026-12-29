data {
  int<lower=1> P;
  int<lower=1> J;
  int<lower=1> O;
  int<lower=2> C;
  array[P, J] int<lower=1, upper=C> y;
  matrix[C, O] Z;
  matrix[J, O] W;
}
parameters {
  vector[P] theta;
  matrix[P, J] gamma;
  matrix[J, O] a;
  matrix[J, O] d;
  vector<lower=0>[J] a_star;
}
model {
  theta ~ std_normal();
  to_vector(gamma) ~ std_normal();
  to_vector(a) ~ normal(0, 2);
  to_vector(d) ~ normal(0, 2);
  a_star ~ lognormal(0, 2);
  for (person in 1:P) {
    for (item in 1:J) {
      vector[O] attractiveness =
        to_vector(a[item]) * theta[person]
        + to_vector(d[item])
        + to_vector(W[item]) * (a_star[item] * gamma[person, item]);
      y[person, item] ~ categorical_logit(Z * attractiveness);
    }
  }
}
generated quantities {
  vector[P * J] log_lik;
  for (person in 1:P) {
    for (item in 1:J) {
      vector[O] attractiveness =
        to_vector(a[item]) * theta[person]
        + to_vector(d[item])
        + to_vector(W[item]) * (a_star[item] * gamma[person, item]);
      log_lik[(person - 1) * J + item] =
        categorical_logit_lpmf(y[person, item] | Z * attractiveness);
    }
  }
}
