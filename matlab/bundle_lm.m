function [p,res,jac]=bundle_lm(fun,p,debug,max_iterations)
% BUNDLE_LM Minimize a sum of squared residuals using adaptive LM damping.
% The Jacobian returned by fun must be sparse or full and contain the
% derivatives of the residual vector with respect to p.

if nargin < 3 || isempty(debug)
    debug = false;
end
if nargin < 4 || isempty(max_iterations)
    max_iterations = 100;
end

[res,jac] = fun(p);
if isempty(res)
    error('bundle_lm:NoMeasurements','At least one residual is required.');
end
validate_linearization(res,jac,numel(p));

lambda = 1e-3;
nu = 2;
cost = 0.5 * (res' * res);

for iteration = 1:max_iterations
    gradient = jac' * res;
    hessian = jac' * jac;
    diagonal = full(diag(hessian));
    diagonal_scale = max(max(diagonal),1) * 1e-12;
    diagonal = max(diagonal,diagonal_scale);

    if norm(gradient,inf) <= 1e-10 * max(1,norm(res))
        break;
    end

    damped_hessian = hessian + lambda * spdiags(diagonal,0,numel(p),numel(p));
    step = -(damped_hessian \ gradient);
    if any(~isfinite(step))
        lambda = lambda * nu;
        nu = 2 * nu;
        if lambda > 1e16
            break;
        end
        continue;
    end

    [trial_res,trial_jac] = fun(p + step);
    if all(isfinite(trial_res(:))) && all(isfinite(nonzeros(trial_jac))) && ...
            size(trial_jac,1) == numel(trial_res) && ...
            size(trial_jac,2) == numel(p)
        trial_cost = 0.5 * (trial_res' * trial_res);
        predicted_reduction = -(gradient' * step + 0.5 * step' * hessian * step);
        actual_reduction = cost - trial_cost;
        if predicted_reduction > 0
            rho = actual_reduction / predicted_reduction;
        else
            rho = -Inf;
        end
    else
        trial_cost = Inf;
        actual_reduction = -Inf;
        rho = -Inf;
    end

    if isfinite(rho) && rho > 0 && actual_reduction > 0
        previous_cost = cost;
        p = p + step;
        res = trial_res;
        jac = trial_jac;
        cost = trial_cost;
        lambda = lambda * max(1/3,1 - (2*rho - 1)^3);
        nu = 2;

        if debug
            fprintf('LM %3d: cost %.6g, rho %.3g, lambda %.3g\n', ...
                iteration,cost,rho,lambda);
        end

        if norm(step) <= 1e-10 * (norm(p) + 1e-10) || ...
                previous_cost - cost <= 1e-12 * max(eps,previous_cost)
            break;
        end
    else
        lambda = lambda * nu;
        nu = 2 * nu;
        if debug
            fprintf('LM %3d: rejected step, cost %.6g, lambda %.3g\n', ...
                iteration,cost,lambda);
        end
        if lambda > 1e16
            break;
        end
    end
end

% Ensure returned derivatives correspond exactly to the returned parameters.
[res,jac] = fun(p);
validate_linearization(res,jac,numel(p));
end

function validate_linearization(res,jac,num_parameters)
if ~isvector(res) || size(jac,1) ~= numel(res) || ...
        size(jac,2) ~= num_parameters
    error('bundle_lm:InvalidLinearization', ...
        'The residual vector and Jacobian dimensions are inconsistent.');
end
if any(~isfinite(res(:))) || any(~isfinite(nonzeros(jac)))
    error('bundle_lm:NonfiniteLinearization', ...
        'Residuals and Jacobian entries must be finite.');
end
end
