% Test the factorization option of Marginals
import gtsam.*

% A weak prior and a tight link. The covariance of both points is known.
priorSigma = 10;
x1 = symbol('x', 1);
x2 = symbol('x', 2);
values = Values;
values.insert(x1, Point3(0, 0, 0));
values.insert(x2, Point3(1, 0, 0));
keys = KeyVector;
keys.push_back(x1);
keys.push_back(x2);

for linkSigma = [1, 1e-6]
    graph = NonlinearFactorGraph;
    graph.add(PriorFactorPoint3(x1, Point3(0, 0, 0), noiseModel.Isotropic.Sigma(3, priorSigma)));
    graph.add(BetweenFactorPoint3(x1, x2, Point3(1, 0, 0), noiseModel.Isotropic.Sigma(3, linkSigma)));
    expected = kron([priorSigma^2, priorSigma^2; priorSigma^2, priorSigma^2 + linkSigma^2], eye(3));

    linearGraph = graph.linearize(values);
    marginals = {Marginals(graph, values, Marginals.Factorization.QR), ...
        Marginals(linearGraph, values, Marginals.Factorization.QR), ...
        Marginals(linearGraph, values.zeroVectors(), Marginals.Factorization.QR)};
    if linkSigma == 1
        marginals{end + 1} = Marginals(graph, values);
        marginals{end + 1} = Marginals(graph, values, Marginals.Factorization.CHOLESKY);
    end

    for i = 1:numel(marginals)
        CHECK('marginal covariance', norm(marginals{i}.marginalCovariance(x2) - expected(4:6, 4:6)) < 1e-6);
        CHECK('joint covariance', norm(marginals{i}.jointMarginalCovariance(keys).fullMatrix() - expected) < 1e-6);
    end
end

% Cholesky, the default, rejects the tight link.
rejected = false;
try
    Marginals(graph, values).marginalCovariance(x2);
catch exception
    rejected = contains(exception.message, 'Indeterminate linear system');
end
CHECK('Cholesky rejects the tight link', rejected);
