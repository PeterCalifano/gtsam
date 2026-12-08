% Test linearization of factors with fixed-size Jacobians, whose C++ type has no MATLAB class
import gtsam.*

pose = Pose3(Rot3.RzRyRx(0.1, 0.2, 0.3), [1; 2; 3]);
values = Values;
values.insert(1, Pose3);
values.insert(2, pose);
values.insert(3, [0; 0; 5]);

%% The measurement matches the values, so the second Jacobian is the whitening matrix
factor = BetweenFactorPose3(1, 2, pose, noiseModel.Isotropic.Sigma(6, 0.1));
linear = factor.linearize(values);
CHECK('BetweenFactor type', isa(linear, 'gtsam.GaussianFactor'));
Ab = linear.augmentedJacobian();
CHECK('BetweenFactor size', isequal(size(Ab), [6, 13]));
CHECK('BetweenFactor Jacobian', norm(Ab(:, 7:12) - 10 * eye(6)) < 1e-9);
CHECK('BetweenFactor right-hand side', norm(Ab(:, 13)) < 1e-9);

%% A point on the optical axis at depth 5 moves by f/5 pixels per unit
factor = GenericProjectionFactorCal3_S2([320; 240], noiseModel.Unit.Create(2), 1, 3, ...
    Cal3_S2(500, 500, 0, 320, 240));
[A, b] = factor.linearize(values).jacobian();
CHECK('Projection Jacobian', norm(A(:, 7:9) - [100, 0, 0; 0, 100, 0]) < 1e-9);
CHECK('Projection right-hand side', norm(b) < 1e-9);

%% Factors of a linear graph
graph = NonlinearFactorGraph;
graph.add(factor);
linearGraph = graph.linearize(values);
CHECK('Graph factor', isequal(linearGraph.at(0).augmentedJacobian(), [A, b]));

%% Types with their own MATLAB class keep it
graph.add(PriorFactorPose3(2, pose, noiseModel.Unit.Create(6)));
CHECK('Nonlinear factor class', isa(graph.at(1), 'gtsam.PriorFactorPose3'));
CHECK('Linear factor class', isa(graph.at(1).linearize(values), 'gtsam.JacobianFactor'));

%% A factor outlives its graph and its other handles
linear = linearGraph.at(0);
other = linearGraph.at(0);
clear linearGraph
delete(other);
CHECK('Factor lifetime', isequal(linear.augmentedJacobian(), [A, b]));
