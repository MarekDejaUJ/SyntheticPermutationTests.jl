using SHA

function seed64(s::AbstractString)::UInt64
    h = sha256(s)
    x = UInt64(0)
    @inbounds for i in 1:8
        x |= UInt64(h[i]) << (8 * (i - 1))
    end
    return x
end
