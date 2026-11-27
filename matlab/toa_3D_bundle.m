ffunction [xopt,yopt,res,jac]=toa_3D_bundle(d,x,y,inliers,debug)
% TOA_3D_BUNDLE Fit TOA distances using an optional m-by-n inlier mask.

if nargin < 4 || isempty(inliers)
    inliers = isfinite(d);
end
if nargin < 5
    debug = false;
end
if ~isequal(size(inliers),size(d))
    error('toa_3D_bundle:InvalidMask','inliers must have the same size as d.');
end

inliers = logical(inliers) & isfinite(d);
[I,J] = find(inliers);
ind = sub2ind(size(d),I,J);
D = d(ind);
[xopt,yopt,res,jac] = bundletoa(D,I,J,x,y,debug);
