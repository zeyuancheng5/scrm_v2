data {
  int<lower=1> P;
  int<lower=1> J;
  int<lower=1> O;
  int<lower=2> C;
  array[P, J] int<lower=1, upper=C> y;
  matrix[C, O] Z;
}
parameters {
  vector[P] theta;
  matrix[J, O] a;
  matrix[J, O] d;
}
model {
  theta ~ std_normal();
  to_vector(a) ~ normal(0, 2);
  to_vector(d) ~ normal(0, 2);
  for (person in 1:P) {
    for (item in 1:J) {
      vector[O] attractiveness = to_vector(a[item]) * theta[person] + to_vector(d[item]);
      y[person, item] ~ categorical_logit(Z * attractiveness);
    }
  }
}
generated quantities {
  vector[P * J] log_lik;
  for (person in 1:P) {
    for (item in 1:J) {
      vector[O] attractiveness = to_vector(a[item]) * theta[person] + to_vector(d[item]);
      log_lik[(person - 1) * J + item] =
        categorical_logit_lpmf(y[person, item] | Z * attractiveness);
    }
  }
}
