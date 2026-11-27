function [xopt,yopt,oopt,res,jac]=bundletdoa(D,I,J,xt,yt,ot,debug,xinorm)
% BUNDLE TDOA Optimize distances plus one offset per sender.
% xinorm is accepted for compatibility with the historical interface.

if nargin < 7
    debug = false;
end
if nargin < 8
    xinorm = []; %#ok<NASGU>
end

m = size(xt,2);
n = size(yt,2);
p = [xt(:); yt(:); ot(:)];
[p,res,jac] = bundle_lm(@evaluate,p,debug);
xopt = reshape(p(1:3*m),3,m);
yopt = reshape(p(3*m+1:3*m+3*n),3,n);
oopt = reshape(p(3*m+3*n+1:end),size(ot));

    function [r,A] = evaluate(q)
        x = reshape(q(1:3*m),3,m);
        y = reshape(q(3*m+1:3*m+3*n),3,n);
        o = reshape(q(3*m+3*n+1:end),size(ot));
        [r,A] = calcresandjac(D,I,J,x,y,o);
    end
end

function [res,jac]=calcresandjac(D,I,J,x,y,o)
nn = numel(D);
m = size(x,2);
n = size(y,2);
V = x(:,I)-y(:,J);
Vt = V';
distance = sqrt(sum(V.^2,1))';
inverse_distance = zeros(size(distance));
nonzero = distance > 0;
inverse_distance(nonzero) = 1 ./ distance(nonzero);
offset = reshape(o(J(:)),[],1);
res = distance+offset-D(:);

rows = (1:nn)';
xcols = [(I(:)-1)*3+1, (I(:)-1)*3+2, (I(:)-1)*3+3];
ycols = [(J(:)-1)*3+1+3*m, (J(:)-1)*3+2+3*m, ...
    (J(:)-1)*3+3+3*m];
ocols = 3*m+3*n+J(:);
columns = [xcols,ycols,ocols];
values = [Vt(:,1).*inverse_distance, Vt(:,2).*inverse_distance, ...
    Vt(:,3).*inverse_distance, -Vt(:,1).*inverse_distance, ...
    -Vt(:,2).*inverse_distance, -Vt(:,3).*inverse_distance, ...
    ones(nn,1)];
jac = sparse(reshape(repmat(rows,1,7),[],1),reshape(columns,[],1), ...
    reshape(values,[],1),nn,3*m+3*n+n);
end
