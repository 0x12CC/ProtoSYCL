#pragma once

#include <cstddef>
#include <cstring>
#include <iterator>
#include <type_traits>

#include "function_objects.hpp"
#include "group_functions.hpp"

namespace sycl {

template <typename Group, typename Ptr, typename Predicate>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<Ptr>)
bool joint_any_of(Group g, Ptr first, Ptr last, Predicate pred) {
  for (auto it = first; it != last; ++it) {
    if (pred(*it))
      return true;
  }
  return false;
}

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
bool any_of_group(Group g, bool pred);

template <typename Group, typename T, typename Predicate>
  requires(is_group_v<std::decay_t<Group>>)
bool any_of_group(Group g, T x, Predicate pred) {
  return any_of_group(g, pred(x));
}

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
bool any_of_group(Group g, bool pred) {
  group_barrier(g);
  auto &dst_scratch = (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(pred));
  std::memcpy(dst_scratch.data(), &pred, sizeof(pred));

  group_barrier(g);
  for (int i = 0; i < g.get_local_linear_range(); ++i) {
    auto &src_scratch = (*detail::get_scratch(g))[i];
    bool value;
    std::memcpy(&value, src_scratch.data(), sizeof(value));
    if (value)
      return true;
  }
  return false;
}

template <typename Group, typename Ptr, typename Predicate>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<Ptr>)
bool joint_all_of(Group g, Ptr first, Ptr last, Predicate pred) {
  for (auto it = first; it != last; ++it) {
    if (!pred(*it))
      return false;
  }
  return true;
}

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
bool all_of_group(Group g, bool pred);

template <typename Group, typename T, typename Predicate>
  requires(is_group_v<std::decay_t<Group>>)
bool all_of_group(Group g, T x, Predicate pred) {
  return all_of_group(g, pred(x));
}

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
bool all_of_group(Group g, bool pred) {
  group_barrier(g);
  auto &dst_scratch = (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(pred));
  std::memcpy(dst_scratch.data(), &pred, sizeof(pred));

  group_barrier(g);
  for (int i = 0; i < g.get_local_linear_range(); ++i) {
    bool value;
    const std::vector<std::byte> &src_scratch = (*detail::get_scratch(g))[i];
    std::memcpy(&value, src_scratch.data(), sizeof(value));
    if (!value)
      return false;
  }
  return true;
}

template <typename Group, typename Ptr, typename Predicate>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<Ptr>)
bool joint_none_of(Group g, Ptr first, Ptr last, Predicate pred) {
  for (auto it = first; it != last; ++it) {
    if (pred(*it))
      return false;
  }
  return true;
}

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
bool none_of_group(Group g, bool pred);

template <typename Group, typename T, typename Predicate>
  requires(is_group_v<std::decay_t<Group>>)
bool none_of_group(Group g, T x, Predicate pred) {
  return none_of_group(g, pred(x));
}

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
bool none_of_group(Group g, bool pred) {
  return !any_of_group(g, pred);
}

template <typename Group, typename T>
  requires(std::is_same_v<std::decay_t<Group>, sub_group> &&
           std::is_trivially_copyable_v<T>)
T shift_group_left(Group g, T x, typename Group::linear_id_type delta = 1) {
  group_barrier(g);
  std::vector<std::byte> &dst_scratch =
      (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(x));
  std::memcpy(dst_scratch.data(), &x, sizeof(x));

  group_barrier(g);
  const std::uint64_t source_id =
      (g.get_local_linear_id() + delta) % g.get_local_linear_range();
  const std::vector<std::byte> &src_scratch =
      (*detail::get_scratch(g))[source_id];
  std::memcpy(&x, src_scratch.data(), sizeof(x));
  return x;
}

template <typename Group, typename T>
  requires(std::is_same_v<std::decay_t<Group>, sub_group> &&
           std::is_trivially_copyable_v<T>)
T shift_group_right(Group g, T x, typename Group::linear_id_type delta = 1) {
  group_barrier(g);
  std::vector<std::byte> &dst_scratch =
      (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(x));
  std::memcpy(dst_scratch.data(), &x, sizeof(x));

  group_barrier(g);
  const std::uint64_t source_id =
      (g.get_local_linear_id() + g.get_local_linear_range() - delta) %
      g.get_local_linear_range();
  const std::vector<std::byte> &src_scratch =
      (*detail::get_scratch(g))[source_id];
  std::memcpy(&x, src_scratch.data(), sizeof(x));
  return x;
}

template <typename Group, typename T>
  requires(std::is_same_v<std::decay_t<Group>, sub_group> &&
           std::is_trivially_copyable_v<T>)
T permute_group_by_xor(Group g, T x, typename Group::linear_id_type mask) {
  group_barrier(g);
  std::vector<std::byte> &dst_scratch =
      (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(x));
  std::memcpy(dst_scratch.data(), &x, sizeof(x));

  group_barrier(g);
  const std::uint64_t source_id =
      (g.get_local_linear_id() ^ mask) % g.get_local_linear_range();
  const std::vector<std::byte> &src_scratch =
      (*detail::get_scratch(g))[source_id];
  std::memcpy(&x, src_scratch.data(), sizeof(x));
  return x;
}

template <typename Group, typename T>
  requires(std::is_same_v<std::decay_t<Group>, sub_group> &&
           std::is_trivially_copyable_v<T>)
T select_from_group(Group g, T x, typename Group::id_type remote_local_id) {
  group_barrier(g);
  std::vector<std::byte> &dst_scratch =
      (*detail::get_scratch(g))[g.get_local_id()];
  dst_scratch.resize(sizeof(x));
  std::memcpy(dst_scratch.data(), &x, sizeof(x));

  group_barrier(g);
  const std::vector<std::byte> &src_scratch =
      (*detail::get_scratch(g))[remote_local_id];
  std::memcpy(&x, src_scratch.data(), sizeof(x));
  return x;
}

template <typename Group, typename Ptr, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<Ptr>)
T joint_reduce(Group g, Ptr first, Ptr last, T init, BinaryOperation binary_op);

template <typename Group, typename Ptr, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<Ptr>)
std::iterator_traits<Ptr>::value_type joint_reduce(Group g, Ptr first, Ptr last,
                                                   BinaryOperation binary_op) {
  constexpr auto init = sycl::known_identity<
      BinaryOperation, typename std::iterator_traits<Ptr>::value_type>::value;
  return joint_reduce(g, first, last, init, binary_op);
}

template <typename Group, typename Ptr, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<Ptr>)
T joint_reduce(Group g, Ptr first, Ptr last, T init,
               BinaryOperation binary_op) {
  T acc = init;
  for (Ptr it = first; it != last; ++it)
    acc = binary_op(acc, *it);
  return acc;
}

template <typename Group, typename V, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T reduce_over_group(Group g, V x, T init, BinaryOperation binary_op);

template <typename Group, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T reduce_over_group(Group g, T x, BinaryOperation binary_op) {
  constexpr auto init = sycl::known_identity<BinaryOperation, T>::value;
  return reduce_over_group(g, x, init, binary_op);
}

template <typename Group, typename V, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T reduce_over_group(Group g, V x, T init, BinaryOperation binary_op) {
  group_barrier(g);
  std::vector<std::byte> &dst_scratch =
      (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(x));
  std::memcpy(dst_scratch.data(), &x, sizeof(x));

  group_barrier(g);
  T result = init;
  for (std::size_t i = 0; i < g.get_local_linear_range(); ++i) {
    V val;
    const auto &src_scratch = (*detail::get_scratch(g))[i];
    std::memcpy(&val, src_scratch.data(), sizeof(val));
    result = binary_op(result, val);
  }
  return result;
}

template <typename Group, typename InPtr, typename OutPtr, typename T,
          typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<InPtr> &&
           std::is_pointer_v<OutPtr>)
OutPtr joint_exclusive_scan(Group g, InPtr first, InPtr last, OutPtr result,
                            T init, BinaryOperation binary_op);

template <typename Group, typename InPtr, typename OutPtr,
          typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<InPtr> &&
           std::is_pointer_v<OutPtr>)
OutPtr joint_exclusive_scan(Group g, InPtr first, InPtr last, OutPtr result,
                            BinaryOperation binary_op) {
  constexpr auto init = sycl::known_identity<
      BinaryOperation,
      typename std::iterator_traits<OutPtr>::value_type>::value;
  return joint_exclusive_scan(g, first, last, result, init, binary_op);
}

template <typename Group, typename InPtr, typename OutPtr, typename T,
          typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<InPtr> &&
           std::is_pointer_v<OutPtr>)
OutPtr joint_exclusive_scan(Group g, InPtr first, InPtr last, OutPtr result,
                            T init, BinaryOperation binary_op) {
  OutPtr out = result;
  T acc = init;
  for (InPtr it = first; it != last; ++it, ++out) {
    *out = acc;
    acc = binary_op(acc, *it);
  }
  return out;
}

template <typename Group, typename V, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T exclusive_scan_over_group(Group g, V x, T init, BinaryOperation binary_op);

template <typename Group, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T exclusive_scan_over_group(Group g, T x, BinaryOperation binary_op) {
  constexpr auto init = sycl::known_identity<BinaryOperation, T>::value;
  return exclusive_scan_over_group(g, x, init, binary_op);
}

template <typename Group, typename V, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T exclusive_scan_over_group(Group g, V x, T init, BinaryOperation binary_op) {
  group_barrier(g);
  std::vector<std::byte> &dst_scratch =
      (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(x));
  std::memcpy(dst_scratch.data(), &x, sizeof(x));

  group_barrier(g);
  T result = init;
  for (std::size_t i = 0; i < g.get_local_linear_id(); ++i) {
    V val;
    const std::vector<std::byte> &src_scratch = (*detail::get_scratch(g))[i];
    std::memcpy(&val, src_scratch.data(), sizeof(val));
    result = binary_op(result, val);
  }
  return result;
}

template <typename Group, typename InPtr, typename OutPtr, typename T,
          typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<InPtr> &&
           std::is_pointer_v<OutPtr>)
OutPtr joint_inclusive_scan(Group g, InPtr first, InPtr last, OutPtr result,
                            BinaryOperation binary_op, T init);

template <typename Group, typename InPtr, typename OutPtr,
          typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<InPtr> &&
           std::is_pointer_v<OutPtr>)
OutPtr joint_inclusive_scan(Group g, InPtr first, InPtr last, OutPtr result,
                            BinaryOperation binary_op) {
  constexpr auto init = sycl::known_identity<
      BinaryOperation,
      typename std::iterator_traits<OutPtr>::value_type>::value;
  return joint_inclusive_scan(g, first, last, result, binary_op, init);
}

template <typename Group, typename InPtr, typename OutPtr, typename T,
          typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>> && std::is_pointer_v<InPtr> &&
           std::is_pointer_v<OutPtr>)
OutPtr joint_inclusive_scan(Group g, InPtr first, InPtr last, OutPtr result,
                            BinaryOperation binary_op, T init) {
  OutPtr out = result;
  for (InPtr it = first; it != last; ++it, ++out) {
    if (it == first)
      *out = binary_op(init, *it);
    else
      *out = binary_op(*(out - 1), *it);
  }
  return out;
}

template <typename Group, typename V, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T inclusive_scan_over_group(Group g, V x, BinaryOperation binary_op, T init);

template <typename Group, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T inclusive_scan_over_group(Group g, T x, BinaryOperation binary_op) {
  constexpr auto init = sycl::known_identity<BinaryOperation, T>::value;
  return inclusive_scan_over_group(g, x, binary_op, init);
}

template <typename Group, typename V, typename T, typename BinaryOperation>
  requires(is_group_v<std::decay_t<Group>>)
T inclusive_scan_over_group(Group g, V x, BinaryOperation binary_op, T init) {
  group_barrier(g);
  std::vector<std::byte> &dst_scratch =
      (*detail::get_scratch(g))[g.get_local_linear_id()];
  dst_scratch.resize(sizeof(x));
  std::memcpy(dst_scratch.data(), &x, sizeof(x));

  group_barrier(g);
  T result = init;
  for (std::size_t i = 0; i <= g.get_local_linear_id(); ++i) {
    V val;
    const std::vector<std::byte> &src_scratch = (*detail::get_scratch(g))[i];
    std::memcpy(&val, src_scratch.data(), sizeof(val));
    result = binary_op(result, val);
  }
  return result;
}

} // namespace sycl
