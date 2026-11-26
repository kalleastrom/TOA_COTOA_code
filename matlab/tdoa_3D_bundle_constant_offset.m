function [xopt,yopt,oopt,res,jac]=tdoa_3D_bundle_constant_offset(d,x,y,o,inliers);
% [xopt,yopt]=toa_3D_bundle(d,x,y,inliers);
% bundle adjustment, non-linear minimization of
%  sum_ij ( d(i,j)-sqrt(sum( (x(:,i)-y(:,j)).^2 )) )^2
% Input: 
%   d - measurement matrix - size mxn
%   x - 3xm matrix initial estimate
%   y - 3xn matrix initial estimate
%   o is an initial estimated offset
%   inliers - (optional) mxn logical matrix of inliers

if nargin<5,
    inliers = isfinite(d);
end
%keyboard;
[I,J,D]=find(inliers);
ind = sub2ind(size(d),I,J);
D = d(ind);
[xopt,yopt,oopt,res,jac]=bundletdoa_constant_offset(D,I,J,x,y,o);
