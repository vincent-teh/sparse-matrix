#include "sparse_matrix.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <ostream>
#include <vector>

/*
 * Calculate the total number of stored elements including padding.
 */
static std::size_t calc_n_entries(const std::size_t n_chunks,
                                  const std::size_t n_rows,
                                  const std::vector<unsigned int> &row_lengths,
                                  std::vector<std::size_t> &chunk_lengths,
                                  std::vector<std::size_t> &chunk_offsets)
{
    for (std::size_t c = 0; c < n_chunks; ++c) {
        const std::size_t chunk_start_row = c * CHUNK_SIZE;
        const std::size_t chunk_end_row =
            std::min(chunk_start_row + CHUNK_SIZE, n_rows);

        // Find maximum row length in this chunk (sigma=1 means no sorting)
        unsigned int max_row_length = 0;
        for (unsigned int row = chunk_start_row; row < chunk_end_row; ++row)
            max_row_length = std::max(max_row_length, row_lengths[row]);

        chunk_lengths[c] = max_row_length;
        chunk_offsets[c + 1] = chunk_offsets[c] + max_row_length * CHUNK_SIZE;
    }

    return chunk_offsets[n_chunks];
}

template <typename Number>
SparseMatrix<Number>::SparseMatrix(const std::vector<unsigned int> &row_lengths,
                                   const MemorySpace memory_space,
                                   const MPI_Comm communicator)
    : communicator(communicator),
      memory_space(memory_space)
{
    m_n_rows = row_lengths.size();
    m_row_starts = new std::size_t[m_n_rows + 1];

#ifdef SELL_CS
    m_n_chunks = (m_n_rows + CHUNK_SIZE - 1) / CHUNK_SIZE;
    m_chunk_offsets_host.resize(m_n_chunks + 1);
    m_chunk_lengths_host.resize(m_n_chunks);

    m_chunk_offsets_host[0] = 0;

    m_n_entries = calc_n_entries(m_n_chunks,
                                 m_n_rows,
                                 row_lengths,
                                 m_chunk_lengths_host,
                                 m_chunk_offsets_host);

    if (memory_space == MemorySpace::CUDA) {
#ifndef DISABLE_CUDA
        AssertCuda(cudaMalloc(&m_chunk_offsets,
                              (m_n_chunks + 1) * sizeof(std::size_t)));
        AssertCuda(cudaMalloc(&m_chunk_lengths,
                              m_n_chunks * sizeof(std::size_t)));

        AssertCuda(cudaMemcpy(m_chunk_offsets,
                              m_chunk_offsets_host.data(),
                              (m_n_chunks + 1) * sizeof(std::size_t),
                              cudaMemcpyHostToDevice));
        AssertCuda(cudaMemcpy(m_chunk_lengths,
                              m_chunk_lengths_host.data(),
                              m_n_chunks * sizeof(std::size_t),
                              cudaMemcpyHostToDevice));

        // Allocate column indices and values in SELL-C-sigma layout
        AssertCuda(cudaMalloc(&m_column_indices_device,
                              m_n_entries * sizeof(unsigned int)));
        AssertCuda(cudaMalloc(&m_values_device, m_n_entries * sizeof(Number)));

        const unsigned int n_blocks = (m_n_entries + block_size - 1) / block_size;
        n_global_nonzero_entries = mpi_sum(m_n_entries, communicator);

        if (m_n_entries > 0) {
            set_entries<<<n_blocks, block_size>>>(
                m_n_entries, 0U, m_column_indices_device);
            set_entries<<<n_blocks, block_size>>>(
                m_n_entries, Number(0), m_values_device);
            AssertCuda(cudaPeekAtLastError());
        } else {
            std::cout << "Constructor: n_entries == 0, skipping GPU initialization.\n";
        }
#endif
    } else {
        m_column_indices_host.resize(m_n_entries, 0);
        m_values_host.resize(m_n_entries, Number(0));

        for (std::size_t i = 0; i < m_n_chunks + 1; ++i)
            m_chunk_offsets_host[i] = m_chunk_offsets_host[i];
        for (std::size_t i = 0; i < m_n_chunks; ++i)
            m_chunk_lengths_host[i] = m_chunk_lengths_host[i];
        n_global_nonzero_entries = mpi_sum(m_n_entries, communicator);
    }

#else
    #pragma omp parallel for
    for (unsigned int row = 0; row < m_n_rows + 1; ++row)
        m_row_starts[row] = 0;

    for (unsigned int row = 0; row < m_n_rows; ++row)
        m_row_starts[row + 1] = m_row_starts[row] + row_lengths[row];

    const std::size_t n_entries = m_row_starts[m_n_rows];

    if (memory_space == MemorySpace::CUDA) {
        std::size_t *host_row_starts = m_row_starts;
        m_row_starts = 0;
        AssertCuda(cudaMalloc(&m_row_starts, (m_n_rows + 1) * sizeof(std::size_t)));
        AssertCuda(cudaMemcpy(m_row_starts,
                              host_row_starts,
                              (m_n_rows + 1) * sizeof(std::size_t),
                              cudaMemcpyHostToDevice));
        delete[] host_row_starts;

        AssertCuda(cudaMalloc(&m_column_indices_device,
                              n_entries * sizeof(unsigned int)));
        AssertCuda(cudaMalloc(&m_values_device, n_entries * sizeof(Number)));

#ifndef DISABLE_CUDA
        const unsigned int n_blocks = (n_entries + block_size - 1) / block_size;
        set_entries<<<n_blocks, block_size>>>(n_entries, 0U, m_column_indices_device);
        set_entries<<<n_blocks, block_size>>>(n_entries, Number(0), m_values_device);
        AssertCuda(cudaPeekAtLastError());
#endif
    } else {
        m_column_indices_device = new unsigned int[n_entries];
        m_values_device = new Number[n_entries];

        #pragma omp parallel for
        for (std::size_t i = 0; i < n_entries; ++i)
            m_column_indices_device[i] = 0;

        #pragma omp parallel for
        for (std::size_t i = 0; i < n_entries; ++i)
            m_values_device[i] = 0;
    }

    n_global_nonzero_entries = mpi_sum(n_entries, communicator);
#endif
}

// Insert non-zero entries into the sparse matrix structure for a single row
template <typename Number>
void SparseMatrix<Number>::add_row(unsigned int row,
                                   std::vector<unsigned int> &columns_of_row,
                                   std::vector<Number> &values_in_row)
{
#ifdef SELL_CS
    if (columns_of_row.size() != values_in_row.size()) {
        std::cout << "Error: column_indices and values must have the same size!"
                  << std::endl;
        std::abort();
    }

    const unsigned int chunk = row / CHUNK_SIZE;
    const unsigned int local_row = row % CHUNK_SIZE;

    const std::size_t chunk_start = m_chunk_offsets_host[chunk];
    const unsigned int chunk_length = m_chunk_lengths_host[chunk];

    if (columns_of_row.size() > chunk_length) {
        std::cout << "Error: row " << row << " contains more elements than "
                  << "the chunk allows (" << columns_of_row.size()
                  << " > " << chunk_length << ")" << std::endl;
        std::abort();
    }

    // Fill entries in column-major order
    for (unsigned int j = 0; j < columns_of_row.size(); ++j) {
        const std::size_t idx = chunk_start + j * CHUNK_SIZE + local_row;
        m_column_indices_host[idx] = columns_of_row[j];
        m_values_host[idx] = values_in_row[j];
    }
#else
    if (columns_of_row.size() != values_in_row.size()) {
        std::cout << "column_indices and values must have the same size!"
                  << std::endl;
        std::abort();
    }
    for (unsigned int i = 0; i < columns_of_row.size(); ++i) {
        m_column_indices_device[m_row_starts[row] + i] = columns_of_row[i];
        m_values_device[m_row_starts[row] + i] = values_in_row[i];
    }
#endif
}

template <typename Number>
SparseMatrix<Number> SparseMatrix<Number>::copy_to_device()
{
    if (memory_space == MemorySpace::CUDA) {
        std::cout << "Copy between device matrices not implemented" << std::endl;
        exit(EXIT_FAILURE);
        return SparseMatrix(
            std::vector<unsigned int>(), MemorySpace::CUDA, communicator);
    }
#ifdef SELL_CS
    std::size_t n_entries = m_values_host.size();

    std::vector<unsigned int> row_lengths(m_n_rows);
    for (std::size_t c = 0; c < m_n_chunks; ++c) {
        auto len = m_chunk_lengths_host[c];
        auto start = c * CHUNK_SIZE;
        auto end = std::min(start + CHUNK_SIZE, m_n_rows);
        for (std::size_t r = start; r < end; ++r)
            row_lengths[r] = len;
    }

    SparseMatrix<Number> other(row_lengths, MemorySpace::CUDA, communicator);
    AssertCuda(cudaMemcpy(other.m_chunk_offsets,
                          m_chunk_offsets_host.data(),
                          m_chunk_offsets_host.size() * sizeof(std::size_t),
                          cudaMemcpyHostToDevice));
    AssertCuda(cudaMemcpy(other.m_chunk_lengths,
                          m_chunk_lengths_host.data(),
                          m_chunk_lengths_host.size() * sizeof(std::size_t),
                          cudaMemcpyHostToDevice));
    AssertCuda(cudaMemcpy(other.m_column_indices_device,
                          m_column_indices_host.data(),
                          n_entries * sizeof(unsigned int),
                          cudaMemcpyHostToDevice));
    AssertCuda(cudaMemcpy(other.m_values_device,
                          m_values_host.data(),
                          n_entries * sizeof(Number),
                          cudaMemcpyHostToDevice));

    // Copy global metadata
    other.m_n_rows = m_n_rows;
    other.n_global_nonzero_entries = n_global_nonzero_entries;
    return other;
#else
    std::vector<unsigned int> row_lengths(m_n_rows);
    for (unsigned int i = 0; i < m_n_rows; ++i)
        row_lengths[i] = m_row_starts[i + 1] - m_row_starts[i];

    SparseMatrix other(row_lengths, MemorySpace::CUDA, communicator);
    const auto t1 = std::chrono::steady_clock::now();
    AssertCuda(cudaMemcpy(other.m_column_indices_device,
                          m_column_indices_device,
                          m_row_starts[m_n_rows] * sizeof(unsigned int),
                          cudaMemcpyHostToDevice));
    AssertCuda(cudaMemcpy(other.m_values_device,
                          m_values_device,
                          m_row_starts[m_n_rows] * sizeof(Number),
                          cudaMemcpyHostToDevice));
    cudaDeviceSynchronize();
    const double time =
        std::chrono::duration_cast<std::chrono::duration<double>>(
            std::chrono::steady_clock::now() - t1)
            .count();
    std::cout << "Time: " << time << " BW: "
              << (m_row_starts[m_n_rows] * sizeof(unsigned int) +
                  m_row_starts[m_n_rows] * sizeof(Number)) /
                     time * 1e-9
              << std::endl;

    return other;
#endif
}

template <typename Number>
SparseMatrix<Number>::SparseMatrix(const SparseMatrix<Number> &other)
    : communicator(other.communicator),
      memory_space(other.memory_space),
      m_n_rows(other.m_n_rows),
      n_global_nonzero_entries(other.n_global_nonzero_entries)
{
#ifdef SELL_CS
    m_n_chunks = other.m_n_chunks;
    m_n_entries = other.m_n_entries;

    m_chunk_offsets_host = other.m_chunk_offsets_host; // size = n_chunks + 1
    m_chunk_lengths_host = other.m_chunk_lengths_host; // size = n_chunks

    if (memory_space == MemorySpace::CUDA) {
#ifndef DISABLE_CUDA
        AssertCuda(cudaMalloc(&m_chunk_offsets,
                              (m_n_chunks + 1) * sizeof(std::size_t)));
        AssertCuda(cudaMemcpy(m_chunk_offsets,
                              other.m_chunk_offsets,
                              (m_n_chunks + 1) * sizeof(std::size_t),
                              cudaMemcpyDeviceToDevice));

        AssertCuda(cudaMalloc(&m_chunk_lengths,
                              m_n_chunks * sizeof(std::size_t)));
        AssertCuda(cudaMemcpy(m_chunk_lengths,
                              other.m_chunk_lengths,
                              m_n_chunks * sizeof(std::size_t),
                              cudaMemcpyDeviceToDevice));

        AssertCuda(cudaMalloc(&m_column_indices_device,
                              m_n_entries * sizeof(unsigned int)));
        AssertCuda(cudaMemcpy(m_column_indices_device,
                              other.m_column_indices_device,
                              m_n_entries * sizeof(unsigned int),
                              cudaMemcpyDeviceToDevice));

        AssertCuda(cudaMalloc(&m_values_device, m_n_entries * sizeof(Number)));
        AssertCuda(cudaMemcpy(m_values_device,
                              other.m_values_device,
                              m_n_entries * sizeof(Number),
                              cudaMemcpyDeviceToDevice));
#endif
    } else {
        m_column_indices_host = other.m_column_indices_host;
        m_values_host = other.m_values_host;
    }
#else
    // ---------- classic CSR branch ----------
    if (memory_space == MemorySpace::CUDA) {
        AssertCuda(cudaMalloc(&m_row_starts, (m_n_rows + 1) * sizeof(std::size_t)));
        AssertCuda(cudaMemcpy(m_row_starts,
                              other.m_row_starts,
                              (m_n_rows + 1) * sizeof(std::size_t),
                              cudaMemcpyDeviceToDevice));

        std::size_t n_entries = 0;
        AssertCuda(cudaMemcpy(&n_entries,
                              other.m_row_starts + m_n_rows,
                              sizeof(std::size_t),
                              cudaMemcpyDeviceToHost));

        AssertCuda(cudaMalloc(&m_column_indices_device,
                              n_entries * sizeof(unsigned int)));
        AssertCuda(cudaMemcpy(m_column_indices_device,
                              other.m_column_indices_device,
                              n_entries * sizeof(unsigned int),
                              cudaMemcpyDeviceToDevice));

        AssertCuda(cudaMalloc(&m_values_device, n_entries * sizeof(Number)));
        AssertCuda(cudaMemcpy(m_values_device,
                              other.m_values_device,
                              n_entries * sizeof(Number),
                              cudaMemcpyDeviceToDevice));
    } else {
    }
#endif
}

template <typename Number>
void SparseMatrix<Number>::apply(const Vector<Number> &src,
                                 Vector<Number> &dst) const
{
    if (m() != src.size_on_this_rank() || m() != dst.size_on_this_rank()) {
        std::cout << "vector sizes of src " << src.size_on_this_rank()
                  << " and dst " << dst.size_on_this_rank()
                  << " do not match matrix size " << m() << std::endl;
        std::abort();
    }

    // main loop for the sparse matrix-vector product
    if (memory_space == MemorySpace::CUDA) {
#ifndef DISABLE_CUDA
#ifndef SELL_CS
        const unsigned int block_size = 256;
        const unsigned int grid_size = (m_n_rows + block_size - 1) / block_size;

        compute_spmv<<<grid_size, block_size>>>(
            m_n_rows,
            m_row_starts,
            m_column_indices_device,
            m_values_device,
            src.begin(),
            dst.begin());
#else
        const unsigned int block_size = CHUNK_SIZE;
        const unsigned int grid_size = m_n_chunks;

        compute_cs_spmv<<<grid_size, block_size>>>(
            m_n_chunks,
            static_cast<std::size_t>(CHUNK_SIZE),
            m_chunk_offsets,
            m_chunk_lengths,
            m_column_indices_device,
            m_values_device,
            src.begin(),
            dst.begin());

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cout << "Kernel launch error: " << cudaGetErrorString(err)
                      << std::endl;
            std::abort();
        }
#endif

        // Check for any kernel launch errors
        AssertCuda(cudaPeekAtLastError());
        AssertCuda(cudaDeviceSynchronize());
        AssertCuda(cudaPeekAtLastError());
#endif
    } else {
        #pragma omp parallel for
        for (unsigned int row = 0; row < m_n_rows; ++row) {
            Number sum = 0;
            for (std::size_t idx = m_row_starts[row]; idx < m_row_starts[row + 1];
                 ++idx)
                sum += m_values_device[idx] * src(m_column_indices_device[idx]);
            dst(row) = sum;
        }
    }

#ifdef HAVE_MPI
    MPI_Waitall(mpi_requests.size(), mpi_requests.data(), MPI_STATUSES_IGNORE);

    // work on the off-processor data. do not do it in parallel because we do
    // not know whether two parts would work on the same entry of the result
    // vector
    for (auto &entry : ghost_entries)
        dst(entry.index_within_result) +=
            entry.value * receive_data[entry.index_within_offproc_vector];
#endif
}

template class SparseMatrix<float>;
template class SparseMatrix<double>;
