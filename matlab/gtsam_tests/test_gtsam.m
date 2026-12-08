% Test runner script - runs each test 

%% wrapper
% Run first: this test expects a fresh MATLAB process.
display 'Starting: testWrapperDeconstructorGuard'
testWrapperDeconstructorGuard;

%% geometry
display 'Starting: testCal3Unified'
testCal3Unified

display 'Starting: testPose2'
testPose2

display 'Starting: testPose3'
testPose3

%% linear
display 'Starting: testKalmanFilter'
testKalmanFilter

display 'Starting: testJacobianFactor'
testJacobianFactor

%% nonlinear
display 'Starting: testValues'
testValues

display 'Starting: testLinearize'
testLinearize

display 'Starting: testGradients'
testGradients

display 'Starting: testCustomFactor'
testCustomFactor

display 'Starting: testAugmentedLagrangianSolver'
testAugmentedLagrangianSolver

display 'Starting: testQpFormulations'
testQpFormulations

display 'Starting: testLpProblem'
testLpProblem

display 'Starting: testQcqpProblem'
testQcqpProblem

display 'Starting: testMosekSDP'
testMosekSDP

display 'Starting: testFixedLagSmootherRetention'
testFixedLagSmootherRetention

%% navigation
display 'Starting: testRotatingImuCovariance'
testRotatingImuCovariance

%% SLAM
display 'Starting: testPriorFactor'
testPriorFactor

display 'Starting: testISAM2Params'
testISAM2Params

display 'Starting: testMarginals'
testMarginals

%% examples
display 'Starting: testLocalizationExample'
testLocalizationExample

display 'Starting: testOdometryExample'
testOdometryExample

display 'Starting: testPlanarSLAMExample'
testPlanarSLAMExample

display 'Starting: testPose2SLAMExample'
testPose2SLAMExample

display 'Starting: testPose3SLAMExample'
testPose3SLAMExample

display 'Starting: testSFMExample'
testSFMExample

display 'Starting: testStereoVOExample'
testStereoVOExample

display 'Starting: testVisualISAMExample'
testVisualISAMExample

display 'Starting: testProperties'
testProperties

%% MATLAB specific
display 'Starting: testUtilities'
testUtilities

display 'Starting: testNumericalDerivative'
testNumericalDerivative

if(exist('testSerialization.m','file') && ...
   ismethod('gtsam.Pose2', 'string_serialize') && ...
   ismethod('gtsam.Values', 'string_serialize') && ...
   ismethod('gtsam.NonlinearFactorGraph', 'string_serialize'))
    display 'Starting: testSerialization'
    testSerialization
end

% end of tests
display 'Tests complete!'
