function [xopt,yopt,res,jac]=bundletoa(D,I,J,xt,yt,debug)
% BUNDLETOA Optimize TOA distances with an analytic sparse Jacobian.

if nargin < 6
    debug = false;
end

m = size(xt,2);
n = size(yt,2);
p = [xt(:); yt(:)];
[p,res,jac] = bundle_lm(@evaluate,p,debug);
xopt = reshape(p(1:3*m),3,m);
yopt = reshape(p(3*m+1:end),3,n);

    function [r,A] = evaluate(q)
        x = reshape(q(1:3*m),3,m);
        y = reshape(q(3*m+1:end),3,n);
        [r,A] = calcresandjac(D,I,J,x,y);
    end
end

function [res,jac]=calcresandjac(D,I,J,x,y)
nn = numel(D);
m = size(x,2);
n = size(y,2);
V = x(:,I)-y(:,J);
Vt = V';
distance = sqrt(sum(V.^2,1))';
inverse_distance = zeros(size(distance));
nonzero = distance > 0;
inverse_distance(nonzero) = 1 ./ distance(nonzero);
res = distance-D(:);

rows = (1:nn)';
xcols = [(I(:)-1)*3+1, (I(:)-1)*3+2, (I(:)-1)*3+3];
ycols = [(J(:)-1)*3+1+3*m, (J(:)-1)*3+2+3*m, ...
    (J(:)-1)*3+3+3*m];
values = [Vt(:,1).*inverse_distance, Vt(:,2).*inverse_distance, ...
    Vt(:,3).*inverse_distance, -Vt(:,1).*inverse_distance, ...
    -Vt(:,2).*inverse_distance, -Vt(:,3).*inverse_distance];
jac = sparse(reshape(repmat(rows,1,6),[],1), ...
    reshape([xcols,ycols],[],1),reshape(values,[],1),nn,3*m+3*n);
end
