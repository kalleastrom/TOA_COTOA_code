function [xopt,yopt,oopt,res,jac]=tdoa_3D_bundle(d,x,y,o,inliers,debug)
% TDOA_3D_BUNDLE Fit distances plus one offset per sender.
% d is an m-by-n measurement matrix; x and y are 3-by-m and 3-by-n.
% inliers is an optional m-by-n logical mask. debug enables LM diagnostics.

if nargin < 5 || isempty(inliers)
    inliers = isfinite(d);
end
if nargin < 6
    debug = false;
end
if ~isequal(size(inliers),size(d))
    error('tdoa_3D_bundle:InvalidMask','inliers must have the same size as d.');
end

inliers = logical(inliers) & isfinite(d);
[I,J] = find(inliers);
ind = sub2ind(size(d),I,J);
D = d(ind);
[xopt,yopt,oopt,res,jac] = bundletdoa(D,I,J,x,y,o,debug);
