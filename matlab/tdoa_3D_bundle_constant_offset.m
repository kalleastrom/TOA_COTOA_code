function [xopt,yopt,oopt,res,jac]=tdoa_3D_bundle_constant_offset(d,x,y,o,inliers,debug)
% TDOA_3D_BUNDLE_CONSTANT_OFFSET Fit distances plus one shared offset.

if nargin < 5 || isempty(inliers)
    inliers = isfinite(d);
end
if nargin < 6
    debug = false;
end
if ~isequal(size(inliers),size(d))
    error('tdoa_3D_bundle_constant_offset:InvalidMask', ...
        'inliers must have the same size as d.');
end

inliers = logical(inliers) & isfinite(d);
[I,J] = find(inliers);
ind = sub2ind(size(d),I,J);
D = d(ind);
[xopt,yopt,oopt,res,jac] = bundletdoa_constant_offset( ...
    D,I,J,x,y,o,debug);
