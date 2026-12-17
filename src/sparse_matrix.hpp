#ifndef sparse_matrix_hpp
#define sparse_matrix_hpp

#include <cstddef>
#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <omp.h>
#include <utility>
#include <vector>

#include "vector.hpp"

// #define SELL_CS  // Enable calculation using SELL-C-sigma
#define CHUNK_SIZE 32

#ifndef DISABLE_CUDA
template <typename Number>
__global__ void compute_spmv(const std::size_t N,
                             const std::size_t *row_starts,
                             const unsigned int *column_indices,
                             const Number *values,
                             const Number *x,
                             Number *y)
{
    std::size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        Number sum = 0;
        for (std::size_t idx = row_starts[row]; idx < row_starts[row + 1]; ++idx) {
            sum += values[idx] * x[column_indices[idx]];
        }
        y[row] = sum;
    }
}

/**
 * @brief Implementation of the SELL-C-sigma SpMV kernel.
 *
 * @tparam Number Float or Double
 * @param num_chunks Total number of chunks (i.e. ceil(total rows / C)).
 * @param chunk_height Height of each chunk, C (e.g. 32).
 * @param chunk_offsets Array of size [num_chunks + 1] holding chunk start offsets.
 * @param chunk_lengths Array of size [num_chunks] holding max row length per chunk.
 * @param col_indices Array of column indices for non-zero values in the matrix.
 * @param values Array of values and padded zeros.
 * @param x Input dense vector.
 * @param y Output dense vector.
 */
template <typename Number>
__global__ void compute_cs_spmv(const std::size_t num_chunks,
                                const std::size_t chunk_height,
                                const std::size_t *chunk_offsets,
                                const std::size_t *chunk_lengths,
                                const unsigned int *col_indices,
                                const Number *values,
                                const Number *x,
                                Number *y)
{
    std::size_t global_row = blockIdx.x * blockDim.x + threadIdx.x;
    std::size_t chunk_id = global_row / chunk_height;
    std::size_t local_row = global_row % chunk_height;

    if (chunk_id >= num_chunks)
        return;

    std::size_t offset = chunk_offsets[chunk_id];
    std::size_t row_stride = chunk_height;
    std::size_t row_start = offset + local_row;
    std::size_t row_length = chunk_lengths[chunk_id];

    Number sum = 0;
    for (std::size_t j = 0; j < row_length; ++j) {
        std::size_t idx = row_start + j * row_stride;
        sum += values[idx] * x[col_indices[idx]];
    }

    y[global_row] = sum;
}
#endif

// Sparse matrix in compressed row storage (CRS) or SELL-C-sigma format
template <typename Number>
class SparseMatrix
{
public:
    static const int block_size = Vector<Number>::block_size;

    SparseMatrix(const std::vector<unsigned int> &row_lengths,
                 const MemorySpace memory_space,
                 const MPI_Comm communicator);

    ~SparseMatrix()
    {
        if (memory_space == MemorySpace::CUDA) {
#ifndef DISABLE_CUDA
#ifndef SELL_CS
            cudaFree(m_row_starts);
#endif
            cudaFree(m_column_indices_device);
            cudaFree(m_values_device);
#ifdef SELL_CS
            cudaFree(m_chunk_offsets);
            cudaFree(m_chunk_lengths);
#endif
#endif
        } else {
            delete[] m_row_starts;
            delete[] m_column_indices_device;
            delete[] m_values_device;
        }
    }

    SparseMatrix(const SparseMatrix &other);

    // do not allow copying matrix
    SparseMatrix operator=(const SparseMatrix &other) = delete;

    unsigned int m() const
    {
        return m_n_rows;
    }

    std::size_t n_nonzero_entries() const
    {
        return n_global_nonzero_entries;
    }

    void add_row(unsigned int row,
                 std::vector<unsigned int> &columns_of_row,
                 std::vector<Number> &values_in_row);

    void allocate_ghost_data_memory(const std::size_t n_ghost_entries)
    {
        ghost_entries.clear();
        ghost_entries.reserve(n_ghost_entries);
        #pragma omp parallel for
        for (unsigned int i = 0; i < n_ghost_entries; ++i) {
            ghost_entries[i].index_within_result = 0;
            ghost_entries[i].index_within_offproc_vector = 0;
            ghost_entries[i].value = 0.;
        }
    }

    void add_ghost_entry(const unsigned int local_row,
                         const unsigned int offproc_column,
                         const Number value)
    {
        GhostEntryCoordinateFormat entry;
        entry.value = value;
        entry.index_within_result = local_row;
        entry.index_within_offproc_vector = offproc_column;
        ghost_entries.push_back(entry);
    }

    void set_send_and_receive_information(
        std::vector<std::pair<unsigned int, std::vector<unsigned int>>> send_indices,
        std::vector<std::pair<unsigned int, unsigned int>> receive_indices)
    {
        this->send_indices = send_indices;
        std::size_t send_size = 0;
        for (auto i : send_indices)
            send_size += i.second.size();
        send_data.resize(send_size);

        this->receive_indices = receive_indices;
        std::size_t receive_size = 0;
        for (auto i : receive_indices)
            receive_size += i.second;
        receive_data.resize(receive_size);

        const unsigned int my_mpi_rank = get_my_mpi_rank(communicator);

        if (receive_size > ghost_entries.size()) {
            std::cout << "Error, you requested exchange of more entries than what "
                      << "there are ghost entries allocated in the matrix, which "
                      << "does not make sense. Check matrix setup." << std::endl;
            std::abort();
        }
    }

    void apply(const Vector<Number> &src, Vector<Number> &dst) const;

    SparseMatrix copy_to_device();

    std::size_t memory_consumption() const
    {
        return n_global_nonzero_entries * (sizeof(Number) + sizeof(unsigned int)) +
               (m_n_rows + 1) * sizeof(decltype(*m_row_starts)) +
               sizeof(GhostEntryCoordinateFormat) * ghost_entries.capacity();
    }

private:
    MPI_Comm communicator;
    std::size_t m_n_rows;
    std::size_t *m_row_starts;
    unsigned int *column_indices;
    Number *values;
    std::size_t n_global_nonzero_entries;
    MemorySpace memory_space;

    struct GhostEntryCoordinateFormat {
        unsigned int index_within_result;
        unsigned int index_within_offproc_vector;
        Number value;
    };

    Number *m_values_device;
    unsigned int *m_column_indices_device;

#ifdef SELL_CS
    std::size_t m_n_chunks;
    std::size_t *m_chunk_offsets;
    std::size_t *m_chunk_lengths;
    std::vector<std::size_t> m_chunk_offsets_host;
    std::vector<std::size_t> m_chunk_lengths_host;
    std::vector<unsigned int> m_column_indices_host;
    std::vector<Number> m_values_host;
    std::size_t m_n_entries;
#endif

    std::vector<GhostEntryCoordinateFormat> ghost_entries;

    std::vector<std::pair<unsigned int, std::vector<unsigned int>>> send_indices;
    mutable std::vector<Number> send_data;
    std::vector<std::pair<unsigned int, unsigned int>> receive_indices;
    mutable std::vector<Number> receive_data;
};

#endif
