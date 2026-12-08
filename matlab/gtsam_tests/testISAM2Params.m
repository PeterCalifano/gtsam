% Test the ISAM2 parameters that are std::variant types in C++
import gtsam.*

odometry = Pose2(2, 0, 0.1);
model = noiseModel.Isotropic.Sigma(3, 0.1);
graph = NonlinearFactorGraph;
graph.add(PriorFactorPose2(symbol('x', 1), Pose2, model));
graph.add(BetweenFactorPose2(symbol('x', 1), symbol('x', 2), odometry, model));
initial = Values;
initial.insert(symbol('x', 1), Pose2(0.01, -0.01, 0.01));
initial.insert(symbol('x', 2), Pose2(2.01, 0.01, 0.09));

thresholds = ISAM2ThresholdMap;
thresholds.insert(ISAM2ThresholdMapValue('x', 1e-4 * ones(3, 1)));

optimizationParams = {ISAM2GaussNewtonParams, ISAM2DoglegParams, ISAM2DoglegLineSearchParams};
relinearizeThresholds = {1e-4, thresholds};
for i = 1:numel(optimizationParams)
    for j = 1:numel(relinearizeThresholds)
        params = ISAM2Params;
        params.setOptimizationParams(optimizationParams{i});
        params.setRelinearizeThreshold(relinearizeThresholds{j});
        params.relinearizeSkip = 1;

        isam = ISAM2(params);
        isam.update(graph, initial);
        for iteration = 1:5
            isam.update();
        end
        estimate = isam.calculateEstimate();
        EXPECT('ISAM2 estimate', estimate.atPose2(symbol('x', 2)).equals(odometry, 1e-6));
    end
end
