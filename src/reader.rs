use std::marker::PhantomData;

use hdf5_metno as hdf5;

use ndarray::{s, ArrayD, IxDyn};

/// Read a complete one-dimensional table dataset into memory.
///
/// Use [`iter_table`] instead when the table is too large to load at once.
pub fn read_table<T: hdf5::H5Type>(filename: &str, dataset : &str) -> hdf5::Result<Vec<T>> {
    let file    = hdf5::File::open(filename)?;
    let dataset = file.dataset(dataset)?;
    dataset.read_slice_1d::<T,_>(s![..]).map(|v| v.into_raw_vec_and_offset().0)
}

/// Iterator over rows in a one-dimensional HDF5 table dataset.
///
/// Created by [`iter_table`]. The iterator keeps the file open and buffers one
/// batch of rows at a time.
#[derive(Debug)]
pub struct Hdf5TableIter<T> {
    _file: hdf5::File, // keep file alive
    dataset: hdf5::Dataset,
    index: usize,
    len: usize,
    batch_rows: usize,
    batch: std::vec::IntoIter<T>,
    retry_until: usize,
}

/// Iterate over a one-dimensional table dataset row by row.
///
/// The dataset must have shape `(n_rows,)`. Multidimensional datasets and
/// scalar datasets are rejected. `batch_rows` is the maximum number of rows
/// read per batch and must be greater than zero.
///
/// Rows are read in batches and yielded in dataset order. If a batch read
/// fails, its rows are retried individually so read errors are yielded at
/// their corresponding row positions.
pub fn iter_table<T: hdf5::H5Type>(
    filename: &str,
    dataset: &str,
    batch_rows: usize,
) -> hdf5::Result<Hdf5TableIter<T>> {
    if batch_rows == 0 {
        return Err(hdf5::Error::Internal(
            "iter_table: batch_rows must be greater than zero".to_owned(),
        ));
    }

    let file    = hdf5::File::open(filename)?;
    let dataset = file.dataset(dataset)?;
    let shape   = dataset.shape();

    if shape.len() != 1 {
        let msg = format!("iter_table: expected a one-dimensional table dataset, got shape {shape:?}");
        return Err(hdf5::Error::Internal(msg));
    }

    Ok(Hdf5TableIter {
        _file: file,
        dataset,
        index: 0,
        len: shape[0],
        batch_rows,
        batch: Default::default(),
        retry_until: 0,
    })
}

impl<T> Iterator for Hdf5TableIter<T> where T: hdf5::H5Type {
    type Item = hdf5::Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(row) = self.batch.next() { return Some(Ok(row)); }

        self.batch = Default::default();
        let start  = self.index;
        if start == self.len { return None; }

        let batch_rows = if start < self.retry_until {
            1
        } else {
            self.batch_rows.min(self.len - start)
        };
        let mut end = start + batch_rows;
        let mut rows = self.dataset.read_slice_1d::<T, _>(s![start..end]);
        if rows.is_err() && batch_rows > 1 {
            self.retry_until = end;
            end = start + 1;
            rows = self.dataset.read_slice_1d::<T, _>(s![start..end]);
        }

        self.index = end;
        Some(rows.and_then(|rows| {
            self.batch = rows.into_raw_vec_and_offset().0.into_iter();
            self.batch.next().ok_or_else(|| {
                hdf5::Error::Internal("iter_table: selected slice returned no rows".to_owned())
            })
        }))
    }
}

/// Read a complete array dataset into memory.
///
/// Use [`iter_array`] instead to read one leading-axis entry at a time.
pub fn read_array<T: hdf5::H5Type>(filename: &str, dataset : &str) -> hdf5::Result<ArrayD<T>> {
    let file    = hdf5::File::open(filename)?;
    let dataset = file.dataset(dataset)?;
    dataset.read_dyn::<T>()
        .and_then(|data| {
            let read_shape = data.shape().to_vec();
            data.into_shape_with_order(dataset.shape())
                .map_err(|error| {
                    let msg = format!("could not reshape array of shape {:?}\
                                       into {:?}.\n{}",
                                      read_shape, dataset.shape(), error);
                    hdf5::Error::Internal(msg)
                })
           })
}

/// Iterator over leading-axis entries in an HDF5 array dataset.
///
/// Created by [`iter_array`]. The iterator keeps the file open for as long as
/// iteration continues.
#[derive(Debug)]
pub struct Hdf5ArrayIter<T> {
    _file: hdf5::File, // keep file alive
    dataset: hdf5::Dataset,
    index: usize,
    len: usize,
    ndim: usize,
    _inner_type: PhantomData<T>,
}

/// Iterate over an array dataset along its leading axis.
///
/// For a dataset with shape `(n_entries, 2, 3)`, each yielded item has shape
/// `(2, 3)`. Scalar datasets are rejected.
pub fn iter_array<T: hdf5::H5Type>(filename: &str, dataset: &str) -> hdf5::Result<Hdf5ArrayIter<T>> {
    let file    = hdf5::File::open(filename)?;
    let dataset = file.dataset(dataset)?;
    let shape   = dataset.shape();

    if shape.is_empty() {
        let msg = "iter_array: cannot iterate over a scalar dataset".to_owned();
        return Err(hdf5::Error::Internal(msg));
    }

    Ok(Hdf5ArrayIter{_file: file, dataset, index:0, len: shape[0], ndim: shape.len(), _inner_type: PhantomData})
}


impl<T> Iterator for Hdf5ArrayIter<T> where T: hdf5::H5Type {
    type Item = hdf5::Result<ArrayD<T>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index == self.len { return None; }

        let mut slice = Vec::with_capacity(self.ndim);
        slice.push(hdf5::SliceOrIndex::Index(self.index));
        for _ in 1..self.ndim {
            slice.push(hdf5::SliceOrIndex::Unlimited{start:0, step:1, block:1})
        }
        let slice = hdf5::Hyperslab::from(slice);
        let entry = self.dataset.read_slice::<T, _, IxDyn>(slice);
        self.index += 1;
        return Some(entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use float_eq::assert_float_eq;
    use pretty_assertions::assert_eq;

    use h5rio_macros::h5type;

    #[h5type]
    pub struct DummyData {
        i: u32,
        x: f32,
    }

    #[allow(dead_code)]
    fn setup_file() {
        // This is the file read by the test. It is not produced on every run,
        // but it is available to update the test file if necessary.
        use std::rc::Rc;
        use hdf5_metno as hdf5;
        use ndarray::arr2;
        use crate::TableHdf5Writer;
        use crate::ArrayHdf5Writer;

        let file = "data/table_and_array.h5";
        let file = hdf5::File::create(file).unwrap();
        let file = Rc::new(file);
        let w    = TableHdf5Writer::new(Rc::clone(&file), "/group/table", 3).unwrap();

        w.write(DummyData{i:  5, x: 1.62}).unwrap();
        w.write(DummyData{i:  1, x: 2.72}).unwrap();
        w.write(DummyData{i: 42, x: 3.14}).unwrap();
        drop(w);

        let w = ArrayHdf5Writer::new(Rc::clone(&file), "/group/array", 3, vec![2,3]).unwrap();

        w.write(arr2( &[[ 1.,  2.,  3. ], [ 4.,  5.,  6.]] )).unwrap();
        w.write(arr2( &[[11., 22., 33. ], [44., 55., 66.]] )).unwrap();
        drop(w);
    }

    #[test]
    fn read_table_custom() {
        let read = read_table::<DummyData>("data/table_and_array.h5", "/group/table").unwrap();
        assert_eq!(read[0].i,  5);
        assert_eq!(read[1].i,  1);
        assert_eq!(read[2].i, 42);

        assert_float_eq!(read[0].x, 1.62, ulps<=2);
        assert_float_eq!(read[1].x, 2.72, ulps<=2);
        assert_float_eq!(read[2].x, 3.14, ulps<=2);
    }

    #[rstest::rstest]
    #[case(1)]
    #[case(2)]
    #[case(usize::MAX)]
    fn iter_table_custom(#[case] batch_rows: usize) {
        let mut iter = iter_table::<DummyData>("data/table_and_array.h5", "/group/table", batch_rows)
            .unwrap();

        let first  = iter.next().unwrap().unwrap();
        let second = iter.next().unwrap().unwrap();
        let third  = iter.next().unwrap().unwrap();
        assert!(iter.next().is_none());

        assert_eq!( first.i,  5);
        assert_eq!(second.i,  1);
        assert_eq!( third.i, 42);

        assert_float_eq!( first.x, 1.62, ulps<=2);
        assert_float_eq!(second.x, 2.72, ulps<=2);
        assert_float_eq!( third.x, 3.14, ulps<=2);
    }

    #[test]
    fn iter_table_reads_full_batches_and_a_partial_tail_in_order() {
        let (_dir, filename) = crate::utils::tempfile("iter_table_batches");
        let file = hdf5::File::create(&filename).unwrap();
        let batch_rows = 5;
        let full_rows = 2 * batch_rows;
        let rows: Vec<usize> = (0..full_rows + 3).collect();
        file.new_dataset_builder().with_data(&rows).create("/rows").unwrap();

        let mut iter = iter_table::<usize>(&filename, "/rows", batch_rows).unwrap();
        assert!(iter.batch.as_slice().is_empty());
        assert_eq!(iter.next().unwrap().unwrap(), rows[0]);
        assert_eq!(iter.batch.len(), batch_rows - 1);

        for &row in &rows[1..full_rows] {
            assert_eq!(iter.next().unwrap().unwrap(), row);
        }
        assert_eq!(iter.next().unwrap().unwrap(), rows[full_rows]);
        assert_eq!(iter.batch.len(), 2);
        assert_eq!(iter.collect::<hdf5::Result<Vec<_>>>().unwrap(), rows[full_rows + 1..]);
    }

    #[test]
    fn iter_table_rejects_zero_batch_rows() {
        let err = iter_table::<DummyData>("data/table_and_array.h5", "/group/table", 0)
            .unwrap_err();

        assert!(matches!(err, hdf5::Error::Internal(_)));
        assert!(err.to_string().contains("batch_rows must be greater than zero"));
    }

    #[test]
    fn iter_table_empty_dataset() {
        let (_dir, filename) = crate::utils::tempfile("iter_table_empty_dataset");
        let file = hdf5::File::create(&filename).unwrap();
        file.new_dataset::<i32>().shape([0]).create("/rows").unwrap();

        let mut iter = iter_table::<i32>(&filename, "/rows", 5).unwrap();
        assert!(iter.next().is_none());
        assert!(iter.next().is_none());
    }

    #[test]
    fn iter_table_yields_readable_rows_and_errors_after_failed_batch() {
        let (_dir, filename) = crate::utils::tempfile("iter_table_failed_batch");
        let file = hdf5::File::create(&filename).unwrap();
        let dataset = file.new_dataset::<i32>().shape((4..,)).create("/rows").unwrap();
        dataset.write(&[10, 20, 30, 40]).unwrap();

        let mut iter = iter_table::<i32>(&filename, "/rows", 4).unwrap();
        dataset.resize([2]).unwrap();

        assert_eq!(iter.next().unwrap().unwrap(), 10);
        assert_eq!(iter.next().unwrap().unwrap(), 20);
        assert!(iter.next().unwrap().is_err());
        assert!(iter.next().unwrap().is_err());
        assert!(iter.next().is_none());
    }

    #[test]
    fn iter_table_rejects_multidimensional_dataset() {
        let (_dir, filename) = crate::utils::tempfile("iter_table_rejects_multidimensional_dataset");
        let file             = hdf5::File::create(&filename).unwrap();
        file.new_dataset::<i32>()
            .shape([2, 2])
            .create("/array")
            .unwrap();

        let out = iter_table::<i32>(&filename, "/array", 5);

        assert!(matches!(out, Err(hdf5::Error::Internal(_))));
        assert!(out.unwrap_err().to_string().contains("expected a one-dimensional table dataset"));
    }

    #[test]
    fn read_array_custom() {
        let read = read_array::<f64>("data/table_and_array.h5", "/group/array").unwrap();

        assert_float_eq!(read[[0,0,0]],  1.0, ulps<=2);
        assert_float_eq!(read[[0,0,1]],  2.0, ulps<=2);
        assert_float_eq!(read[[0,0,2]],  3.0, ulps<=2);
        assert_float_eq!(read[[0,1,0]],  4.0, ulps<=2);
        assert_float_eq!(read[[0,1,1]],  5.0, ulps<=2);
        assert_float_eq!(read[[0,1,2]],  6.0, ulps<=2);
        assert_float_eq!(read[[1,0,0]], 11.0, ulps<=2);
        assert_float_eq!(read[[1,0,1]], 22.0, ulps<=2);
        assert_float_eq!(read[[1,0,2]], 33.0, ulps<=2);
        assert_float_eq!(read[[1,1,0]], 44.0, ulps<=2);
        assert_float_eq!(read[[1,1,1]], 55.0, ulps<=2);
        assert_float_eq!(read[[1,1,2]], 66.0, ulps<=2);
    }

    #[test]
    fn iter_array_custom() {
        let mut iter = iter_array::<f64>("data/table_and_array.h5", "/group/array").unwrap();

        let first = iter.next().unwrap().unwrap();
        assert_eq!(first.shape(), &[2, 3]);
        assert_float_eq!(first[[0,0]], 1.0, ulps<=2);
        assert_float_eq!(first[[0,1]], 2.0, ulps<=2);
        assert_float_eq!(first[[0,2]], 3.0, ulps<=2);
        assert_float_eq!(first[[1,0]], 4.0, ulps<=2);
        assert_float_eq!(first[[1,1]], 5.0, ulps<=2);
        assert_float_eq!(first[[1,2]], 6.0, ulps<=2);

        let second = iter.next().unwrap().unwrap();
        assert_eq!(second.shape(), &[2, 3]);
        assert_float_eq!(second[[0,0]], 11.0, ulps<=2);
        assert_float_eq!(second[[0,1]], 22.0, ulps<=2);
        assert_float_eq!(second[[0,2]], 33.0, ulps<=2);
        assert_float_eq!(second[[1,0]], 44.0, ulps<=2);
        assert_float_eq!(second[[1,1]], 55.0, ulps<=2);
        assert_float_eq!(second[[1,2]], 66.0, ulps<=2);

        assert!(iter.next().is_none());
    }

    #[test]
    fn iter_array_rejects_scalar_dataset() {
        let (_dir, filename) = crate::utils::tempfile("iter_array_rejects_scalar_dataset");
        let file             = hdf5::File::create(&filename).unwrap();
        file.new_dataset::<i32>()
            .shape(())
            .create("/scalar")
            .unwrap()
            .write_scalar(&42)
            .unwrap();

        let out = iter_array::<i32>(&filename, "/scalar");

        assert!(matches!(out, Err(hdf5::Error::Internal(_))));
        assert!(out.unwrap_err().to_string().contains("cannot iterate over a scalar dataset"));
    }
}
