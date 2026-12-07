function bPassed = testWrapperDeconstructorGuard()
%% SIGNATURE
% bPassed = testWrapperDeconstructorGuard()
% -------------------------------------------------------------------------------------------------------------
%% DESCRIPTION
% Exercise repeated native deletion after the MATLAB handle has released its pointer.
% Dispatch identifiers come from the matching generated classes, so regeneration can change them.
% Run in a fresh MATLAB process with one matching GTSAM toolbox on the path.
% -------------------------------------------------------------------------------------------------------------
%% INPUT
% None.
% -------------------------------------------------------------------------------------------------------------
%% OUTPUT
% bPassed    True when registered and repeated deletion complete without a native failure.
% -------------------------------------------------------------------------------------------------------------
%% CHANGELOG
% 25-10-2026  Pietro Califano, Codex (GPT-6)     Cover stale collector pointers.
% -------------------------------------------------------------------------------------------------------------
%% DEPENDENCIES
% gtsam_wrapper, gtsam.Values, gtsam.Pose3, gtsam.noiseModel.Isotropic
% -------------------------------------------------------------------------------------------------------------

arguments
end

arguments (Output)
    bPassed (1, 1) logical
end

% Cover ordinary values and the multiple collector registrations in an inheritance chain.
CheckRepeatedDelete_(gtsam.Values(), 'gtsam.Values', 'ptr_gtsamValues');
CheckRepeatedDelete_(gtsam.Pose3(), 'gtsam.Pose3', 'ptr_gtsamPose3');
CheckRepeatedDelete_(gtsam.noiseModel.Isotropic.Sigma(1, 1), ...
                     'gtsam.noiseModel.Isotropic', 'ptr_gtsamnoiseModelIsotropic');

% New native allocations must remain usable after the stale deletion requests.
objValues = gtsam.Values();
assert(objValues.empty());
delete(objValues);
bPassed = true;
fprintf('MATLAB deconstructor guard tests passed.\n');
end

function CheckRepeatedDelete_(objValue, charClassName, charPointerName)
% Resolve the generated dispatch before deletion to avoid allocating native objects afterward.
arguments
    objValue handle
    charClassName (1, :) char
    charPointerName (1, :) char
end

charClassSource = fileread(which(charClassName));
cellDispatch = regexp(charClassSource, ...
                      'function delete\(obj\)\s+gtsam_wrapper\((\d+),', 'tokens', 'once');
assert(~isempty(cellDispatch), 'GTSAM:MissingDeleteDispatch', ...
       'Cannot locate the generated delete dispatch for %s.', charClassName);
dDispatchId = str2double(cellDispatch{1});
ui64ReleasedPointer = uint64(objValue.(charPointerName));

% Keep the released pointer bits and call the native entry point twice after normal deletion.
delete(objValue);
gtsam_wrapper(dDispatchId, ui64ReleasedPointer);
gtsam_wrapper(dDispatchId, ui64ReleasedPointer);
end
